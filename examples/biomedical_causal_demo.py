#!/usr/bin/env python3
"""Biomedical causal extraction example mirroring the 17x cloud-token compression architecture."""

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
        return {"content": '{"supported":true,"complete":true,"exact_fields":true}', "logprobs_content": [{"logprob": -0.01}] * 5, "latency_ms": 8.0}
    return {
        "content": json.dumps({
            "f": [
                [0, "E2 loss_of_function mutation causes E3 in human cohort"],
                [2, "E1 activates E2 enzymatic flux and treats E3 lactic acidosis (cell_line, iv)"],
            ]
        }),
        "logprobs_content": [{"logprob": -0.02}] * 6,
        "latency_ms": 13.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Biomedical causal extraction demo")
    ap.add_argument("--local-url", default="")
    ap.add_argument("--cloud-url", default="")
    ap.add_argument("--cloud-model", default="gpt-4.1-mini")
    args = ap.parse_args()

    schema = RelationSchema(
        name="BiomedicalCausal",
        entity_type_codes={"drug": "D", "target": "T", "disease": "X"},
        relation_codes={"i": "inhibits", "a": "activates", "b": "binds", "m": "modulates", "t": "treats", "c": "causes", "w": "associated_with"},
        valid_subject_types={"drug", "target"},
        valid_object_types={"target", "disease"},
        attribute_specs={"e": {"p": "positive", "n": "negative", "0": "null", "u": "unclear"}},
    )

    doc = DocumentItem(
        doc_id="pmid-pdha1-leigh",
        text=(
            "Loss-of-function mutations in PDHA1 cause X-linked Leigh Syndrome in affected pediatric cohorts. "
            "Baseline lactate levels were recorded at clinic node C:\\ClinicalData\\Cohort42\\raw.csv. "
            "In patient fibroblasts, Sodium Dichloroacetate activates PDHA1 pyruvate dehydrogenase flux and treats Leigh Syndrome bioenergetic failure."
        ),
        entities=[
            EntitySpec("CHEMBL:1254", "drug", ["Sodium Dichloroacetate"]),
            EntitySpec("UNIPROT:P08559", "target", ["PDHA1"]),
            EntitySpec("MONDO:0009723", "disease", ["Leigh Syndrome"]),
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
