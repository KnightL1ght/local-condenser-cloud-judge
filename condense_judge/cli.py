"""Command-line interface and offline multi-domain privacy & compression showcase."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from condense_judge.condenser import LocalCondenser
from condense_judge.judge import RuleBasedMockJudge
from condense_judge.pipeline import HybridPipeline
from condense_judge.privacy import EgressFirewall
from condense_judge.schema import DocumentItem, EntitySpec, RelationSchema
from condense_judge.taguchi import analyze_taguchi, load_telemetry_rows


def _make_demo_chat_fn() -> Any:
    """Simulated local SLM condenser that sees raw local text and outputs E#-anonymized facts."""

    def chat(
        messages: list[dict[str, str]],
        response_schema: dict[str, Any] | None = None,
        max_tokens: int = 260,
        timeout_s: float = 45.0,
    ) -> dict[str, Any]:
        _ = (response_schema, max_tokens, timeout_s)
        sys_p = messages[0]["content"]
        user_p = messages[1]["content"]
        if "strict local auditor" in sys_p:
            content = json.dumps({"supported": True, "complete": True, "exact_fields": True})
            lps = [{"logprob": -0.02}] * 6
            return {"content": content, "logprobs_content": lps, "latency_ms": 9.0}

        if "LegalNDA" in sys_p:
            facts = [[0, "E1 has non-disclosure and IP assignment obligations toward E2 for 5 years"], [1, "E1 liability is capped at E3 unless breach occurs"]]
        elif "FinancialRisk" in sys_p:
            facts = [[0, "E1 disclosed supply chain dependency on E2"], [2, "E1 mitigated chip shortage via dual-sourcing"]]
        else:
            facts = [[0, "E1 activates E2 in rare disease fibroblasts (cell_line, in_vitro)"], [1, "E1 ameliorates E3 cellular pathology"]]
        _ = user_p
        return {
            "content": json.dumps({"f": facts}),
            "logprobs_content": [{"logprob": -0.03}] * 8,
            "latency_ms": 14.0,
        }

    return chat


def run_demo() -> int:
    """Run an end-to-end 3-domain offline showcase proving zero raw-data cloud egress."""
    chat_fn = _make_demo_chat_fn()
    condenser = LocalCondenser(chat_fn=chat_fn)
    judge = RuleBasedMockJudge()
    firewall = EgressFirewall(strict=True)

    demos = [
        (
            "Legal NDA (Confidential M&A)",
            RelationSchema(
                name="LegalNDA",
                entity_type_codes={"party": "P", "counterparty": "C", "amount": "A"},
                relation_codes={"o": "obligated_to", "cap": "liability_capped_at", "br": "breach_triggers"},
                valid_subject_types={"party"},
                valid_object_types={"counterparty", "amount"},
                attribute_specs={"e": {"p": "affirmative", "n": "waived"}},
            ),
            DocumentItem(
                doc_id="nda-acme-helios-001",
                text=(
                    "Helios BioLabs Inc. shall maintain strict confidentiality over all proprietary assays "
                    "owned by Northstar Therapeutics Corp., supervised by counsel@northstarbio.example (555-234-9910) "
                    "from file C:\\Confidential\\Deals\\Helios_NDA_v4.docx, for a period of five years. "
                    "Aggregate indemnification liability of Helios BioLabs Inc. is capped at $25,000,000 unless "
                    "willful breach occurs."
                ),
                entities=[
                    EntitySpec("ORG:HELIOS", "party", ["Helios BioLabs Inc."]),
                    EntitySpec("ORG:NORTHSTAR", "counterparty", ["Northstar Therapeutics Corp."]),
                    EntitySpec("CAP:25M", "amount", ["$25,000,000"]),
                ],
            ),
        ),
        (
            "Financial Filing (10-K Risk Disclosure)",
            RelationSchema(
                name="FinancialRisk",
                entity_type_codes={"issuer": "I", "supplier": "S", "risk": "R"},
                relation_codes={"dep": "depends_on", "dis": "discloses_risk", "mit": "mitigates"},
                valid_subject_types={"issuer"},
                valid_object_types={"supplier", "risk"},
                attribute_specs={"e": {"p": "material", "n": "mitigated"}},
            ),
            DocumentItem(
                doc_id="10k-kestrel-q4",
                text=(
                    "Kestrel Robotics Holdings relies solely on Pacific Wafer Foundry Ltd. for custom ASIC packaging "
                    "per audit log /Users/cfo/sec_drafts/kestrel_risk.txt and contact ir@kestrelrobotics.example. "
                    "Management initiated dual-sourcing protocols with European fabs in Q3. "
                    "Kestrel Robotics Holdings mitigated acute wafer allocation disruption via long-term take-or-pay reserves."
                ),
                entities=[
                    EntitySpec("CIK:00019283", "issuer", ["Kestrel Robotics Holdings"]),
                    EntitySpec("SUP:PACIFIC_WAFER", "supplier", ["Pacific Wafer Foundry Ltd."]),
                ],
            ),
        ),
        (
            "Biomedical Causal (Rare Disease Screening)",
            RelationSchema(
                name="BiomedicalCausal",
                entity_type_codes={"drug": "D", "target": "T", "disease": "X"},
                relation_codes={"a": "activates", "i": "inhibits", "t": "treats", "c": "causes"},
                valid_subject_types={"drug", "target"},
                valid_object_types={"target", "disease"},
                attribute_specs={"e": {"p": "positive", "n": "negative", "0": "null"}},
            ),
            DocumentItem(
                doc_id="pmid-rare-pdha1",
                text=(
                    "Dichloroacetate activates Pyruvate Dehydrogenase Complex in patient-derived skin fibroblasts "
                    "collected under site SSN-000-12-3456 exclusion coding. "
                    "Furthermore, Dichloroacetate ameliorates Leigh Syndrome lactic acidosis phenotypes in vitro."
                ),
                entities=[
                    EntitySpec("CHEMBL:1254", "drug", ["Dichloroacetate"]),
                    EntitySpec("UNIPROT:P08559", "target", ["Pyruvate Dehydrogenase Complex"]),
                    EntitySpec("MONDO:0009723", "disease", ["Leigh Syndrome"]),
                ],
            ),
        ),
    ]

    print("=== condense-judge: Hybrid Local-Condenser + Cloud-Judge Privacy Demo ===")
    print("Guarantee: Raw documents, entity names, and PII stay strictly on local storage.\n")

    for title, schema, doc in demos:
        pipe = HybridPipeline(schema=schema, condenser=condenser, judge=judge, firewall=firewall)
        batch = pipe.process_batch([doc])
        res = batch.results[0]
        audit = res.egress_audit
        print(f"--- Domain: {title} ({doc.doc_id}) ---")
        print(f"1) LOCAL STORAGE ONLY (raw text preview): {doc.text[:110]}...")
        print("2) OUTBOUND CLOUD PACKET (type-only aliases + telegraphic facts):")
        for ln in res.outgoing_packet.splitlines():
            print(f"   | {ln}")
        if audit is not None:
            status = "PASS" if audit.passed else "FAIL"
            print(
                f"3) EgressFirewall: {status} "
                f"(leaks={len(audit.violations)}, entities_anonymized={audit.entities_anonymized}, "
                f"pii_rules={audit.pii_patterns_checked}, bytes {audit.raw_bytes} -> {audit.egress_bytes} [{audit.compression_ratio}x])"
            )
        print(
            f"4) Token Estimate: baseline={batch.est_baseline_tokens} -> cloud={batch.est_cloud_tokens} "
            f"(savings={batch.token_savings_pct}%)"
        )
        print("5) LOCALLY REHYDRATED OUTPUT (with canonical IDs + verbatim byte spans):")
        for j in res.judgments:
            print(
                f"   - ({j.subject_id}) --[{j.relation}, {j.attributes}]--> ({j.object_id}) "
                f"@ bytes {j.quote_byte_span}: \"{j.quote[:80]}...\""
            )
        print()
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="condense_judge", description="Hybrid Local-Condenser + Cloud-Judge CLI")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run offline 3-domain privacy & compression verification demo")
    tp = sub.add_parser("taguchi", help="Analyze Taguchi L4 telemetry JSONL")
    tp.add_argument("--input", required=True, help="Path to telemetry JSONL")
    tp.add_argument("--json", action="store_true", help="Emit JSON report")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "demo":
        return run_demo()
    if args.command == "taguchi":
        rows = load_telemetry_rows(args.input)
        rep = analyze_taguchi(rows)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(f"OPTIMAL COMBO: {rep['optimal_combo']}")
            for r in rep["runs"]:
                print(
                    f"  {r['run_id']} ({r['factor_A']},{r['factor_B']},{r['factor_C']}): "
                    f"docs={r['completed']}/{r['n_docs']} tok={r['total_tokens']} "
                    f"util/10k={r['utility_per_10k_tokens']} S/N={r['sn_run_utility_db']} dB"
                )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
