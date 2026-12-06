#!/usr/bin/env python3
"""Legal M&A NDA example: extract obligations & liability caps without leaking company/PII data."""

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
                [0, "E1 obligated to protect proprietary source code and customer lists of E2 for 3 years"],
                [1, "E1 liability is capped at E3 except in case of gross negligence or willful breach"],
            ]
        }),
        "logprobs_content": [{"logprob": -0.03}] * 6,
        "latency_ms": 12.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Confidential Legal NDA extraction demo")
    ap.add_argument("--local-url", default="", help="Optional live local OpenAI-compat URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--cloud-url", default="", help="Optional live cloud OpenAI-compat URL")
    ap.add_argument("--cloud-model", default="gpt-4.1-mini")
    args = ap.parse_args()

    schema = RelationSchema(
        name="LegalNDA",
        entity_type_codes={"party": "P", "counterparty": "C", "amount": "A"},
        relation_codes={"o": "obligated_to", "cap": "liability_capped_at", "br": "breach_triggers"},
        valid_subject_types={"party"},
        valid_object_types={"counterparty", "amount"},
        attribute_specs={"e": {"p": "affirmative", "n": "waived"}},
    )

    doc = DocumentItem(
        doc_id="nda-vanguard-meridian",
        text=(
            "Vanguard Cloud Systems LLC shall keep confidential all trade secrets and customer lists disclosed "
            "by Meridian Robotics AG via secure counsel legal@meridianrobotics.example (ext. 412-555-0192). "
            "Under Section 9.2, aggregate indemnification liability of Vanguard Cloud Systems LLC is capped at $15,000,000 "
            "unless an intentional breach occurs."
        ),
        entities=[
            EntitySpec("PARTY:VANGUARD", "party", ["Vanguard Cloud Systems LLC"]),
            EntitySpec("CPARTY:MERIDIAN", "counterparty", ["Meridian Robotics AG"]),
            EntitySpec("AMT:15M", "amount", ["$15,000,000"]),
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
