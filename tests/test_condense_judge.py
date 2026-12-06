"""Comprehensive unit and HTTP integration tests for condense_judge."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from condense_judge.condenser import (
    AuditResult,
    CondenseResult,
    LocalCondenser,
    LocalCondenserConfig,
    augment_missing_cooccurrences,
    compress_fact_line,
    prune_cloud_header,
    prune_redundant_facts,
    validate_condensed_fact,
)
from condense_judge.judge import RuleBasedMockJudge
from condense_judge.pipeline import HybridPipeline
from condense_judge.privacy import EgressFirewall, EgressViolationError, EntityVault
from condense_judge.router import FastPathRegistry, HybridRouter, RouterConfig, has_no_valid_pair
from condense_judge.schema import (
    DocumentItem,
    EntitySpec,
    RelationSchema,
    decode_symbolic_judgments,
    split_sentences_byte_aligned,
)
from condense_judge.taguchi import analyze_taguchi


def _sample_schema() -> RelationSchema:
    return RelationSchema(
        name="TestBio",
        entity_type_codes={"drug": "D", "target": "T", "disease": "X"},
        relation_codes={"i": "inhibits", "a": "activates", "t": "treats", "c": "causes"},
        valid_subject_types={"drug", "target"},
        valid_object_types={"target", "disease"},
        attribute_specs={"e": {"p": "positive", "n": "negative", "0": "null"}},
    )


def _sample_doc() -> DocumentItem:
    return DocumentItem(
        doc_id="doc-utf8-1",
        text=(
            "Imatinib inhibits BCR-ABL kinase β-subunit activity in patients (e.g., chronic phase). "
            "Imatinib also treats Chronic Myeloid Leukemia via targeted suppression. "
            "Internal review contact: lead@hospital-demo.example and record 123-45-6789."
        ),
        entities=[
            EntitySpec("CHEMBL:941", "drug", ["Imatinib"]),
            EntitySpec("UNIPROT:P00519", "target", ["BCR-ABL kinase"], acronyms=["BCR-ABL"]),
            EntitySpec("MONDO:0011996", "disease", ["Chronic Myeloid Leukemia"], acronyms=["CML"]),
        ],
    )


class TestSchemaAndSentences(unittest.TestCase):
    def test_utf8_byte_aligned_splits(self) -> None:
        doc = _sample_doc()
        raw_bytes = doc.text.encode("utf-8")
        sents = split_sentences_byte_aligned(doc.text)
        self.assertEqual(len(sents), 3)
        self.assertIn("e.g., chronic phase", sents[0]["text"])
        for s in sents:
            sliced = raw_bytes[s["start"] : s["end"]].decode("utf-8")
            self.assertEqual(sliced, s["text"])

    def test_decode_symbolic_judgments_strips_brackets(self) -> None:
        schema = _sample_schema()
        decoded = decode_symbolic_judgments(["E1 t E3 [p] 1", "E2 t E2 p 0", "bad line"], schema)
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0].subject_alias, "E1")
        self.assertEqual(decoded[0].relation, "treats")
        self.assertEqual(decoded[0].object_alias, "E3")
        self.assertEqual(decoded[0].attributes["e"], "positive")
        self.assertEqual(decoded[0].sentence_idx, 1)


class TestPrivacyAndFirewall(unittest.TestCase):
    def test_vault_anonymizes_and_rehydrates(self) -> None:
        schema = _sample_schema()
        doc = _sample_doc()
        vault = EntityVault(doc, schema)
        sents = split_sentences_byte_aligned(doc.text)

        self.assertEqual(vault.render_full_header(), "E1[D]:Imatinib E2[T]:BCR-ABL kinase E3[X]:Chronic Myeloid Leukemia")
        anon_hdr = vault.render_anonymized_header({"E1", "E3"}, {"E1", "E3"})
        self.assertEqual(anon_hdr, "E1D E3X")
        self.assertNotIn("Imatinib", anon_hdr)

        scrubbed = vault.scrub_text_to_aliases(doc.text)
        self.assertNotIn("Imatinib", scrubbed)
        self.assertNotIn("Chronic Myeloid Leukemia", scrubbed)
        self.assertNotIn("lead@hospital-demo.example", scrubbed)
        self.assertNotIn("123-45-6789", scrubbed)
        self.assertIn("E1", scrubbed)
        self.assertIn("[REDACTED]", scrubbed)

        fw = EgressFirewall(strict=True)
        audit = fw.inspect_packet(doc, vault, f"E1D E3X\n[1] {vault.scrub_text_to_aliases(sents[1]['text'])}")
        self.assertTrue(audit.passed)
        self.assertEqual(audit.violations, [])

        sym = decode_symbolic_judgments(["E1 t E3 p 1"], schema)
        resolved = vault.rehydrate_judgments(sym, sents)
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0].subject_id, "CHEMBL:941")
        self.assertEqual(resolved[0].object_id, "MONDO:0011996")
        self.assertEqual(doc.text.encode("utf-8")[resolved[0].quote_byte_span[0] : resolved[0].quote_byte_span[1]].decode("utf-8"), resolved[0].quote)

    def test_firewall_blocks_entity_pii_and_verbatim(self) -> None:
        schema = _sample_schema()
        doc = _sample_doc()
        vault = EntityVault(doc, schema)
        fw = EgressFirewall(strict=True)

        with self.assertRaises(EgressViolationError) as cm1:
            fw.inspect_packet(doc, vault, "E1D\n[0] Imatinib treats E3.")
        self.assertTrue(any(v.startswith("entity_leak:E1") for v in cm1.exception.violations))

        with self.assertRaises(EgressViolationError) as cm2:
            fw.inspect_packet(doc, vault, "E1D\n[0] E1 note C:\\Secrets\\NDA.txt or test@acme.org.")
        self.assertTrue(any("pii_leak:windows_path" in v for v in cm2.exception.violations))
        self.assertTrue(any("pii_leak:email" in v for v in cm2.exception.violations))

        long_raw = "This confidential clinical dossier contains verbatim proprietary prose exceeding forty five chars!"
        raw_doc = DocumentItem("raw-1", long_raw, [EntitySpec("ID:1", "drug", ["AlphaDrug"])])
        raw_vault = EntityVault(raw_doc, schema)
        with self.assertRaises(EgressViolationError) as cm3:
            fw.inspect_packet(raw_doc, raw_vault, "E1D\n[0] " + long_raw)
        self.assertTrue(any(v.startswith("raw_text_leak") for v in cm3.exception.violations))


class TestCondenserGuards(unittest.TestCase):
    def test_validation_pruning_compression_and_recall_guard(self) -> None:
        schema = _sample_schema()
        doc = _sample_doc()
        vault = EntityVault(doc, schema)
        sents = split_sentences_byte_aligned(doc.text)

        self.assertFalse(validate_condensed_fact("pos", 3))
        self.assertFalse(validate_condensed_fact("E99 inhibits E2 strongly in vitro", 3))
        self.assertTrue(validate_condensed_fact("E1 inhibits E2 kinase (human, cl)", 3))

        facts = [(0, "E1 significantly inhibits E2 in vitro"), (0, "E1 inhibits E2 again"), (1, "E3 only disease line")]
        pruned = prune_redundant_facts(facts, vault, schema)
        self.assertEqual(len(pruned), 1)

        aug, aug_idxs = augment_missing_cooccurrences(pruned, sents, vault, schema)
        self.assertEqual(len(aug), 2)
        self.assertIn(1, aug_idxs)
        # Verify augmented fallback line stays 100% firewall-clean!
        fw = EgressFirewall(strict=True)
        hdr = prune_cloud_header(vault, aug)
        self.assertEqual(hdr, "E1D E2T E3X")
        compressed = [(si, compress_fact_line(ft)) for si, ft in aug]
        pkt = hdr + "\n" + "\n".join(f"[{si}] {ft}" for si, ft in compressed)
        audit = fw.inspect_packet(doc, vault, pkt)
        self.assertTrue(audit.passed)


class TestRouterAndFastPath(unittest.TestCase):
    def test_fast_path_and_kill_switch(self) -> None:
        schema = _sample_schema()
        reg = FastPathRegistry(max_consecutive_failures=5)
        reg.register("NO_VALID_PAIR", has_no_valid_pair)
        only_disease = DocumentItem("d0", "Nothing here.", [EntitySpec("MONDO:1", "disease", ["Asthma"])])
        self.assertEqual(reg.match(only_disease, schema), "NO_VALID_PAIR")

        for _ in range(4):
            reg.record_outcome(False)
        self.assertFalse(reg.disabled)
        reg.record_outcome(True)
        self.assertEqual(reg.consecutive_failures, 0)
        for _ in range(5):
            reg.record_outcome(False)
        self.assertTrue(reg.disabled)
        self.assertIsNone(reg.match(only_disease, schema))

    def test_local_zero_audit_gating(self) -> None:
        doc = _sample_doc()
        router = HybridRouter(RouterConfig(enable_local_zero=True, zero_min_prob=0.95, zero_audit_prob=0.92))
        empty_high = CondenseResult([], "", "", mean_prob=0.97, min_prob=0.92, latency_ms=5.0)
        audit_ok = AuditResult(True, True, True, mean_prob=0.95, latency_ms=4.0)
        ok, _ = router.can_local_zero(doc, empty_high, audit_ok)
        self.assertTrue(ok)

        audit_low_p = AuditResult(True, True, True, mean_prob=0.88, latency_ms=4.0)
        ok2, reason2 = router.can_local_zero(doc, empty_high, audit_low_p)
        self.assertFalse(ok2)
        self.assertIn("audit_prob_low", reason2)

        audit_fail = AuditResult(True, False, True, mean_prob=0.99, latency_ms=4.0)
        ok3, reason3 = router.can_local_zero(doc, empty_high, audit_fail)
        self.assertFalse(ok3)
        self.assertEqual(reason3, "audit_rejected")


class TestHTTPIntegrationAndTaguchi(unittest.TestCase):
    def test_http_mock_llama_server_pipeline_and_telemetry(self) -> None:
        class MockHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                sys_msg = body["messages"][0]["content"]
                user_msg = body["messages"][1]["content"]
                if "strict local auditor" in sys_msg:
                    content = json.dumps({"supported": True, "complete": True, "exact_fields": True})
                    lp = [{"logprob": -0.01}] * 5
                elif "background-doc" in user_msg or "review article" in user_msg:
                    content = json.dumps({"f": []})
                    lp = [{"logprob": -0.01}] * 5
                else:
                    content = json.dumps({"f": [[0, "E1 inhibits E2 kinase activity (human, cl)"]]})
                    lp = [{"logprob": -0.02}] * 6
                resp = json.dumps({
                    "choices": [{"message": {"content": content}, "logprobs": {"content": lp}}]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format, *args) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            schema = _sample_schema()
            condenser = LocalCondenser(LocalCondenserConfig(base_url=url))
            judge = RuleBasedMockJudge()
            with tempfile.TemporaryDirectory() as tmpdir:
                tpath = os.path.join(tmpdir, "telemetry.jsonl")
                pipe = HybridPipeline(schema=schema, condenser=condenser, judge=judge, telemetry_path=tpath)

                docs = [
                    _sample_doc(),
                    DocumentItem("d-zero-aud", "This review article background-doc summarizes past studies.", [EntitySpec("D1", "drug", ["DrugX"]), EntitySpec("X1", "disease", ["DiseaseY"])]),
                    DocumentItem("d-fast-path", "Only one entity type present.", [EntitySpec("D2", "drug", ["DrugZ"])]),
                ]
                batch = pipe.process_batch(docs)
                self.assertEqual(batch.tier_counts["cloud_condensed"], 1)
                self.assertEqual(batch.tier_counts["local_zero"], 1)
                self.assertEqual(batch.tier_counts["fast_path"], 1)
                self.assertTrue(batch.results[0].egress_audit.passed)
                self.assertGreater(len(batch.results[0].judgments), 0)
                self.assertGreater(batch.token_savings_pct, 30.0)
                self.assertTrue(os.path.isfile(tpath))

                with open(tpath, encoding="utf-8") as tf:
                    rows = [json.loads(ln) for ln in tf]
                self.assertEqual(len(rows), 3)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_taguchi_analyzer(self) -> None:
        rows = [
            {"run_id": "R1", "factor_A": "A1", "factor_B": "B1", "factor_C": "C1", "utility": 10, "est_total_tokens": 1000},
            {"run_id": "R2", "factor_A": "A1", "factor_B": "B2", "factor_C": "C2", "utility": 10, "est_total_tokens": 250},
            {"run_id": "R3", "factor_A": "A2", "factor_B": "B1", "factor_C": "C2", "utility": 10, "est_total_tokens": 200},
            {"run_id": "R4", "factor_A": "A2", "factor_B": "B2", "factor_C": "C1", "utility": 10, "est_total_tokens": 300},
        ]
        rep = analyze_taguchi(rows)
        self.assertEqual(rep["optimal_combo"], "A2-B2-C2")
        self.assertEqual(len(rep["runs"]), 4)


if __name__ == "__main__":
    unittest.main()
