"""End-to-end HybridPipeline orchestrating local storage privacy, condensation, cloud judging, and telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import time
from typing import Any

from condense_judge.condenser import LocalCondenser
from condense_judge.judge import CloudJudge, estimate_tokens
from condense_judge.privacy import EgressAudit, EgressFirewall, EntityVault
from condense_judge.router import BatchPacker, HybridRouter, has_no_valid_pair
from condense_judge.schema import (
    DocumentItem,
    RelationSchema,
    ResolvedJudgment,
    decode_symbolic_judgments,
    encode_compact_system_prompt,
    split_sentences_byte_aligned,
)


@dataclass
class DocumentResult:
    """Structured output and privacy/token metrics for one document."""

    doc_id: str
    route_tier: str
    route_reason: str
    judgments: list[ResolvedJudgment]
    egress_audit: EgressAudit | None
    outgoing_packet: str
    raw_tokens_est: int
    cloud_tokens_est: int
    local_latency_ms: float


@dataclass
class BatchResult:
    """Aggregated results and savings telemetry across a processed batch."""

    results: list[DocumentResult]
    total_raw_bytes: int
    total_egress_bytes: int
    est_baseline_tokens: int
    est_cloud_tokens: int
    token_savings_pct: float
    compression_ratio: float
    tier_counts: dict[str, int] = field(default_factory=dict)


class HybridPipeline:
    """Coordinates Local Storage -> Local SLM Condenser -> EgressFirewall -> Cloud Symbolic Judge."""

    def __init__(
        self,
        schema: RelationSchema,
        condenser: LocalCondenser,
        judge: CloudJudge,
        firewall: EgressFirewall | None = None,
        router: HybridRouter | None = None,
        telemetry_path: str | None = None,
        run_id: str = "hybrid_run",
        register_default_fast_path: bool = True,
    ) -> None:
        self.schema = schema
        self.condenser = condenser
        self.judge = judge
        self.firewall = firewall or EgressFirewall(strict=True)
        self.router = router or HybridRouter(firewall=self.firewall)
        if register_default_fast_path and not self.router.fast_paths.rules:
            self.router.fast_paths.register("NO_VALID_PAIR", has_no_valid_pair)
        self.telemetry_path = telemetry_path
        self.run_id = run_id

    def process_batch(
        self,
        docs: list[DocumentItem],
        utility_per_doc: float = 10.0,
        factor_A: str = "A2",
        factor_B: str = "B2",
        factor_C: str = "C2",
    ) -> BatchResult:
        sys_prompt = encode_compact_system_prompt(self.schema)
        doc_states: list[dict[str, Any]] = []
        cloud_items: list[tuple[str, str]] = []
        tier_counts: dict[str, int] = {}

        for idx, doc in enumerate(docs, start=1):
            slot_id = str(idx)
            vault = EntityVault(doc, self.schema)
            sentences = split_sentences_byte_aligned(doc.text)
            raw_tokens = estimate_tokens(sys_prompt + "\n" + vault.render_full_header() + "\n" + doc.text)

            fp = self.router.try_fast_path(doc, self.schema)
            if fp is not None:
                tier_counts[fp.tier] = tier_counts.get(fp.tier, 0) + 1
                doc_states.append(
                    {
                        "doc": doc,
                        "slot_id": slot_id,
                        "vault": vault,
                        "sentences": sentences,
                        "tier": fp.tier,
                        "reason": fp.reason,
                        "audit": None,
                        "packet": "",
                        "raw_tokens": raw_tokens,
                        "local_ms": 0.0,
                    }
                )
                continue

            cond_res = self.condenser.condense(doc, vault, sentences, self.schema)
            local_ms = cond_res.latency_ms
            audit_res = None
            if (
                not cond_res.facts
                and self.router.config.enable_local_zero
                and len(doc.entities) <= self.router.config.max_entities_for_local_zero
                and cond_res.mean_prob >= self.router.config.zero_min_prob
            ):
                audit_res = self.condenser.audit_zero_claims(doc, vault, sentences, self.schema)
                local_ms += audit_res.latency_ms

            ok_zero, zero_reason = self.router.can_local_zero(doc, cond_res, audit_res)
            if ok_zero:
                tier_counts["local_zero"] = tier_counts.get("local_zero", 0) + 1
                doc_states.append(
                    {
                        "doc": doc,
                        "slot_id": slot_id,
                        "vault": vault,
                        "sentences": sentences,
                        "tier": "local_zero",
                        "reason": zero_reason,
                        "audit": None,
                        "packet": "",
                        "raw_tokens": raw_tokens,
                        "local_ms": local_ms,
                    }
                )
                continue

            decision = self.router.prepare_cloud_packet(doc, vault, cond_res)
            tier_counts[decision.tier] = tier_counts.get(decision.tier, 0) + 1
            cloud_items.append((slot_id, decision.outgoing_packet))
            doc_states.append(
                {
                    "doc": doc,
                    "slot_id": slot_id,
                    "vault": vault,
                    "sentences": sentences,
                    "tier": decision.tier,
                    "reason": decision.reason,
                    "audit": decision.egress_audit,
                    "packet": decision.outgoing_packet,
                    "raw_tokens": raw_tokens,
                    "local_ms": local_ms,
                }
            )

        cloud_slots: dict[str, list[str]] = {}
        cloud_total_tokens = 0
        if cloud_items:
            batch_payload = BatchPacker.pack(cloud_items)
            slot_ids = [sid for sid, _ in cloud_items]
            judge_resp = self.judge.judge_batch(sys_prompt, batch_payload, slot_ids, self.schema)
            cloud_slots = judge_resp.slots
            cloud_total_tokens = judge_resp.total_tokens

        # Attribute shared batch tokens proportionally by anonymized packet bytes across cloud-routed docs.
        cloud_pkt_bytes = sum(max(1, len(st["packet"].encode("utf-8"))) for st in doc_states if st["tier"] == "cloud_condensed")
        results: list[DocumentResult] = []
        tot_raw_bytes = 0
        tot_egress_bytes = 0
        tot_base_tok = 0

        for st in doc_states:
            doc = st["doc"]
            raw_b = len(doc.text.encode("utf-8"))
            eg_b = len(st["packet"].encode("utf-8"))
            tot_raw_bytes += raw_b
            tot_egress_bytes += eg_b
            tot_base_tok += st["raw_tokens"]

            judgments: list[ResolvedJudgment] = []
            doc_cloud_tok = 0
            if st["tier"] == "cloud_condensed":
                raw_lines = cloud_slots.get(st["slot_id"], [])
                sym = decode_symbolic_judgments(raw_lines, self.schema)
                judgments = st["vault"].rehydrate_judgments(sym, st["sentences"])
                share = max(1, eg_b) / max(1, cloud_pkt_bytes)
                doc_cloud_tok = max(1, round(cloud_total_tokens * share)) if cloud_total_tokens else 0

            res = DocumentResult(
                doc_id=doc.doc_id,
                route_tier=st["tier"],
                route_reason=st["reason"],
                judgments=judgments,
                egress_audit=st["audit"],
                outgoing_packet=st["packet"],
                raw_tokens_est=st["raw_tokens"],
                cloud_tokens_est=doc_cloud_tok,
                local_latency_ms=st["local_ms"],
            )
            results.append(res)

            if self.telemetry_path:
                self._append_telemetry(res, utility_per_doc, factor_A, factor_B, factor_C)

        savings_pct = (1.0 - (cloud_total_tokens / max(1, tot_base_tok))) * 100.0
        comp_ratio = round(tot_raw_bytes / max(1, tot_egress_bytes), 2) if tot_egress_bytes else float(tot_raw_bytes)
        return BatchResult(
            results=results,
            total_raw_bytes=tot_raw_bytes,
            total_egress_bytes=tot_egress_bytes,
            est_baseline_tokens=tot_base_tok,
            est_cloud_tokens=cloud_total_tokens,
            token_savings_pct=round(savings_pct, 2),
            compression_ratio=comp_ratio,
            tier_counts=tier_counts,
        )

    def _append_telemetry(
        self,
        res: DocumentResult,
        utility: float,
        factor_A: str,
        factor_B: str,
        factor_C: str,
    ) -> None:
        parent = os.path.dirname(os.path.abspath(self.telemetry_path or "."))
        if parent:
            os.makedirs(parent, exist_ok=True)
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "run_id": self.run_id,
            "doc_id": res.doc_id,
            "factor_A": factor_A,
            "factor_B": factor_B,
            "factor_C": factor_C,
            "outcome": "submitted",
            "route_tier": res.route_tier,
            "utility": utility,
            "est_total_tokens": res.cloud_tokens_est,
            "n_judgments": len(res.judgments),
            "firewall_passed": True if res.egress_audit is None else res.egress_audit.passed,
        }
        with open(self.telemetry_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
