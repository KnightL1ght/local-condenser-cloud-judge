#!/usr/bin/env python3
"""Financial 10-K / earnings filing example: supplier risk & mitigation without raw filing egress."""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from condense_judge import (
    DocumentItem,
    EgressFirewall,
    EntitySpec,
    HybridPipeline,
    LocalCondenser,
    LocalCondenserConfig,
    OpenAICompatibleJudge,
    RelationSchema,
    RuleBasedMockJudge,
)


def _offline_chat(messages, response_schema=None, max_tokens=260, timeout_s=45.0):
    _ = (response_schema, max_tokens, timeout_s)
    if "strict local auditor" in messages[0]["content"]:
        return {"content": '{"supported":true,"complete":true,"exact_fields":true}', "logprobs_content": [{"logprob": -0.02}] * 5, "latency_ms": 8.0}
    return {
        "content": json.dumps({
            "f": [
                [0, "E1 disclosed single-source dependency on E2 for advanced lithography"],
                [1, "E1 mitigated E3 exposure via prepaid capacity agreements"],
            ]
        }),
        "logprobs_content": [{"logprob": -0.03}] * 6,
        "latency_ms": 11.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Financial filings risk extraction demo")
    ap.add_argument("--local-url", default="")
    ap.add_argument("--cloud-url", default="")
    ap.add_argument("--cloud-model", default="gpt-4.1-mini")
    args = ap.parse_args()

    schema = RelationSchema(
        name="FinancialRisk",
        entity_type_codes={"issuer": "I", "supplier": "S", "risk": "R"},
        relation_codes={"dep": "depends_on", "dis": "discloses_risk", "mit": "mitigates"},
        valid_subject_types={"issuer"},
        valid_object_types={"supplier", "risk"},
        attribute_specs={"e": {"p": "material", "n": "mitigated"}},
    )

    doc = DocumentItem(
        doc_id="10q-solaris-semiconductor",
        text=(
            "Solaris Microelectronics Corp. depends on Kyoto Precision Optics KK for extreme-UV mirror assemblies "
            "referenced in internal path /home/finance/filings/solaris_q2.pdf. "
            "Solaris Microelectronics Corp. mitigated substrate supply disruption by signing multi-year take-or-pay contracts."
        ),
        entities=[
            EntitySpec("TICKER:SLRS", "issuer", ["Solaris Microelectronics Corp."]),
            EntitySpec("VENDOR:KYOTO_OPTICS", "supplier", ["Kyoto Precision Optics KK"]),
            EntitySpec("RISK:SUBSTRATE", "risk", ["substrate supply disruption"]),
        ],
    )

    condenser = (
        LocalCondenser(LocalCondenserConfig(base_url=args.local_url))
        if args.local_url
        else LocalCondenser(chat_fn=_offline_chat)
    )
    judge = (
        OpenAICompatibleJudge(base_url=args.cloud_url, model=args.cloud_model)
        if args.cloud_url
        else RuleBasedMockJudge()
    )
    pipe = HybridPipeline(schema=schema, condenser=condenser, judge=judge, firewall=EgressFirewall(strict=True))
    batch = pipe.process_batch([doc])
    res = batch.results[0]
    print(f"Doc: {res.doc_id} | Firewall passed: {res.egress_audit.passed} | Savings: {batch.token_savings_pct}%")
    print("Cloud packet:\n" + res.outgoing_packet)
    print("Resolved local judgments:")
    for j in res.judgments:
        print(f"  {j.subject_id} --{j.relation} ({j.attributes})--> {j.object_id} @ {j.quote_byte_span}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
