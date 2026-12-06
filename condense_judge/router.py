"""3-tier routing (deterministic fast-path -> audited local zero -> anonymized cloud batch)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from condense_judge.condenser import AuditResult, CondenseResult
from condense_judge.privacy import EgressAudit, EgressFirewall, EntityVault
from condense_judge.schema import DocumentItem, RelationSchema


@dataclass
class FastPathRule:
    """Deterministic zero-token rule returning an empty claim set or skip reason."""

    name: str
    predicate: Callable[[DocumentItem, RelationSchema], bool]


class FastPathRegistry:
    """Tracks deterministic fast-path rules behind a consecutive-inaccuracy kill switch."""

    def __init__(self, max_consecutive_failures: int = 5) -> None:
        self.rules: list[FastPathRule] = []
        self.max_consecutive_failures = max_consecutive_failures
        self.consecutive_failures: int = 0
        self.disabled: bool = False

    def register(self, name: str, predicate: Callable[[DocumentItem, RelationSchema], bool]) -> None:
        self.rules.append(FastPathRule(name=name, predicate=predicate))

    def match(self, doc: DocumentItem, schema: RelationSchema) -> str | None:
        if self.disabled:
            return None
        for rule in self.rules:
            if rule.predicate(doc, schema):
                return rule.name
        return None

    def record_outcome(self, accurate: bool) -> None:
        if accurate:
            self.consecutive_failures = 0
            return
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.max_consecutive_failures:
            self.disabled = True


@dataclass
class RouterConfig:
    """Thresholds controlling Tier-1 local short-circuiting and Tier-2 batching."""

    enable_local_zero: bool = True
    zero_min_prob: float = 0.95
    zero_audit_prob: float = 0.92
    max_entities_for_local_zero: int = 8
    batch_size: int = 4


@dataclass
class RouteDecision:
    """Routing decision produced for a single document."""

    tier: str  # "fast_path", "local_zero", or "cloud_condensed"
    reason: str
    outgoing_packet: str = ""
    egress_audit: EgressAudit | None = None


class BatchPacker:
    """Packs multiple anonymized documents into constant-shape cloud prompt payloads."""

    @staticmethod
    def pack(items: list[tuple[str, str]]) -> str:
        """Render slot-numbered anonymized payloads: [(slot_id, packet_text), ...]."""
        blocks: list[str] = []
        for slot_id, packet in items:
            blocks.append(f"=== {slot_id} ===\n{packet.strip()}")
        return "\n\n".join(blocks)


def has_no_valid_pair(doc: DocumentItem, schema: RelationSchema) -> bool:
    """Built-in deterministic fast-path: doc lacks a distinct valid (subject, object) pair."""
    subjs = {e.entity_id for e in doc.entities if e.kind in schema.valid_subject_types}
    objs = {e.entity_id for e in doc.entities if e.kind in schema.valid_object_types}
    if not subjs or not objs:
        return True
    return all(s == o for s in subjs for o in objs)


class HybridRouter:
    """Routes units across Tier 0 (fast-path), Tier 1 (audited local zero), and Tier 2 (cloud)."""

    def __init__(
        self,
        config: RouterConfig | None = None,
        fast_paths: FastPathRegistry | None = None,
        firewall: EgressFirewall | None = None,
    ) -> None:
        self.config = config or RouterConfig()
        self.fast_paths = fast_paths or FastPathRegistry()
        self.firewall = firewall or EgressFirewall(strict=True)

    def try_fast_path(self, doc: DocumentItem, schema: RelationSchema) -> RouteDecision | None:
        rule_name = self.fast_paths.match(doc, schema)
        if rule_name is not None:
            return RouteDecision(tier="fast_path", reason=f"fast_path:{rule_name}")
        return None

    def can_local_zero(
        self,
        doc: DocumentItem,
        condense_res: CondenseResult,
        audit_res: AuditResult | None,
    ) -> tuple[bool, str]:
        if not self.config.enable_local_zero:
            return False, "local_zero_disabled"
        if condense_res.facts:
            return False, "non_empty_facts"
        if len(doc.entities) > self.config.max_entities_for_local_zero:
            return False, "entity_cap_exceeded"
        if condense_res.mean_prob < self.config.zero_min_prob:
            return False, f"cond_prob_low:{condense_res.mean_prob:.3f}"
        if audit_res is None:
            return False, "missing_audit"
        if not audit_res.all_passed:
            return False, "audit_rejected"
        if audit_res.mean_prob < self.config.zero_audit_prob:
            return False, f"audit_prob_low:{audit_res.mean_prob:.3f}"
        return True, "audited_local_zero"

    def prepare_cloud_packet(
        self,
        doc: DocumentItem,
        vault: EntityVault,
        condense_res: CondenseResult,
    ) -> RouteDecision:
        """Build minimal anonymized packet and enforce EgressFirewall before cloud dispatch."""
        packet = f"{condense_res.anonymized_header}\n{condense_res.anonymized_body}".strip()
        audit = self.firewall.inspect_packet(doc, vault, packet)
        return RouteDecision(
            tier="cloud_condensed",
            reason="condensed_anonymized",
            outgoing_packet=packet,
            egress_audit=audit,
        )
