# local-condenser-cloud-judge (`condense-judge`)

**Your raw data never leaves your storage — local small language models (SLMs) redact, anonymize, and condense documents into typed symbolic facts while cloud frontier LLMs judge at up to 17x lower token cost.**

`condense-judge` is a zero-dependency Python 3.10+ framework extracted from production token-efficiency work in [`raredx-win-optimizer`](https://github.com/KnightL1ght/raredx-win-optimizer) (`848` logged production runs). It turns any document-extraction or structured-judgment pipeline into a strict **local-first, privacy-enforcing hybrid loop**.

---

## Core Architecture & Privacy Boundary

```mermaid
flowchart LR
    subgraph LOCAL ["Your Storage & Local Compute (Zero Cloud Access)"]
        DOC["Raw Documents & PII (Legal, Financial, Clinical)"]
        VAULT["EntityVault (E1..En <-> Real IDs + Byte Offsets)"]
        FP["Tier 0: FastPathRegistry (0 Tokens, 5-Fail Kill Switch)"]
        SLM["Local SLM (llama.cpp / Ollama / vLLM, 7B-9B)"]
        RG["Deterministic Recall Guard + Fact Compression"]
        AUD["Tier 1: Adversarial Local Zero-Claim Audit (0 Cloud Tokens)"]
        DOC --> VAULT
        VAULT --> FP
        FP -- "miss" --> SLM
        SLM --> RG
        RG --> AUD
    end

    FW{{"EgressFirewall (Strict Verification Gate)\nBlocks leaked names, PII & 45+ char prose"}}

    subgraph CLOUD ["Stateless Cloud Judge (Minimal Cost)"]
        CJ["Tier 2: Symbolic Cloud Judge\nReads ONLY 'E1O E2P' + scrubbed clauses"]
    end

    AUD -- "empty + audit passed" --> REHYD["Local Rehydration & Verbatim Quote Anchoring"]
    AUD -- "has facts or uncertain" --> FW
    FW -- "0 violations" --> CJ
    CJ -- "compact tuples ['E1 o E2 p 0']" --> REHYD
```

---

## Privacy & "Data Never Leaves Your Storage" Guarantee

Every sensitive artifact remains strictly on your disk and inside local RAM:

| Stays Strictly on Your Storage | Sent Over the Wire to Cloud Judge (Tier 2 Only) |
| :--- | :--- |
| Full raw documents & prose sentences | Type-only anonymized aliases (`E1P`, `E2C`, `E3A`) |
| Real entity names, company names, patient/gene names | Short scrubbed fact clauses (18-140 chars using `E#`) |
| Emails, SSNs, phone numbers, credit cards, file paths, IPv4s | Compact schema instructions (`ONLY JSON {"1":["S r O e idx"]}`) |
| Byte-aligned verbatim quote offsets & canonical DB IDs | Returned symbolic tuples (`["E1 cap E3 p 1"]`) |

Before any packet leaves your machine, **`EgressFirewall.inspect_packet()`** enforces three deterministic invariants (raising `EgressViolationError` in `strict=True` mode if any check fails):
1. **Zero Entity Leakage:** No raw entity surface string or acronym (length `>= min_entity_len`) may appear in the outbound cloud packet.
2. **Zero PII Pattern Leakage:** Built-in regex detectors block emails, SSNs, phone numbers, credit cards, Windows/POSIX absolute file paths, and IPv4 addresses (plus custom domain regexes).
3. **Zero Raw Prose Leakage:** No sliding 45+ character verbatim substring of the original document may appear in the cloud packet.

> [!NOTE]
> **Threat-model transparency:** `EgressFirewall` guarantees that raw documents, explicit entity identifiers, PII patterns, and verbatim text windows never leave your storage. While an anonymized causal predicate structure (e.g., `"E1 liability capped at E3"`) still traverses to the cloud LLM for reasoning unless solved locally at Tier 0 or Tier 1, zero names, identifiers, or raw passages are exposed.

---

## Empirical Production Benchmark (848 Live Runs)

Measured across `848` production extraction units in [`raredx-win-optimizer`](https://github.com/KnightL1ght/raredx-win-optimizer) comparing pure-cloud extraction against progressive local-condenser hybrid stages:

| Architecture Stage | Cloud Tokens / Unit | Tokens / Utility Pt | Claim Density / Unit | Cloud Token Reduction | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Pure Cloud Baseline (`v3`) | `1,449.0` | `172.50` | `2.80` | `1.0x` (baseline) | Full raw passages sent to cloud |
| Prompt + Search Windowing (`v5.5`) | `838.2` | `102.47` | `1.52` | `1.7x` | Lower cost, context window loss |
| Compact Symbolic Schema + Router (`v8.0`) | `313.2` | `38.98` | `1.36` | `4.6x` | Schema compression alone |
| Local Qwen Condenser v1 (`v9.4`) | `93.5` | `11.98` | `1.00` | `15.5x` | Over-compressed recall drop |
| **Full Hybrid (`v10.0b`: Condenser + Recall Guard + Type-Only Header + Local Zero Audit)** | **`84.5`** | **`10.33`** | **`2.64`** | **`17.1x (94.2% saved)`** | **~94% recall preserved, 0 schema errors, raw data never leaves disk** |

---

## Quickstart (Zero Dependencies, Offline Demo)

Clone and run the 3-domain privacy & compression verification demo immediately using Python 3.10+ stdlib only (no `pip install` needed):

```bash
git clone https://github.com/KnightL1ght/local-condenser-cloud-judge.git
cd local-condenser-cloud-judge
python -m condense_judge demo
```

Run individual domain examples (Legal M&A NDA, 10-K Financial Risk, Biomedical Causal):

```bash
python examples/legal_nda_demo.py
python examples/financial_filings_demo.py
python examples/biomedical_causal_demo.py
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

---

## Connecting a Live Local SLM + Cloud Judge

Point `LocalCondenserConfig` at any local OpenAI-compatible runtime (`llama-server.exe` from `llama.cpp`, Ollama `/v1`, vLLM, or LM Studio) and `OpenAICompatibleJudge` at your preferred cloud endpoint:

```python
from condense_judge import (
    DocumentItem,
    EgressFirewall,
    EntitySpec,
    HybridPipeline,
    LocalCondenser,
    LocalCondenserConfig,
    OpenAICompatibleJudge,
    RelationSchema,
)

schema = RelationSchema(
    name="ContractAudit",
    entity_type_codes={"vendor": "V", "client": "C", "cap": "A"},
    relation_codes={"o": "obligated_to", "cap": "liability_capped_at"},
    valid_subject_types={"vendor"},
    valid_object_types={"client", "cap"},
    attribute_specs={"e": {"p": "affirmative", "n": "waived"}},
)

doc = DocumentItem(
    doc_id="msa-2026-01",
    text="Northwind Analytics Inc. shall indemnify Contoso Bank Ltd. up to $10,000,000.",
    entities=[
        EntitySpec("ORG:NORTHWIND", "vendor", ["Northwind Analytics Inc."]),
        EntitySpec("ORG:CONTOSO", "client", ["Contoso Bank Ltd."]),
        EntitySpec("CAP:10M", "cap", ["$10,000,000"]),
    ],
)

condenser = LocalCondenser(LocalCondenserConfig(base_url="http://127.0.0.1:8080", model="qwen3.5-9b"))
judge = OpenAICompatibleJudge(base_url="https://api.openai.com/v1", model="gpt-4.1-mini")

pipeline = HybridPipeline(
    schema=schema,
    condenser=condenser,
    judge=judge,
    firewall=EgressFirewall(strict=True),
    telemetry_path="runs/telemetry.jsonl",
)
batch = pipeline.process_batch([doc])
```

### Taguchi $L_4(2^3)$ Calibration

Calibrate prompt/router/condenser hyperparameters systematically with Larger-is-Better Signal-to-Noise ratios:

```bash
python -m condense_judge taguchi --input runs/telemetry.jsonl
```

---

## Package Layout

- `condense_judge/schema.py` — Domain-agnostic `EntitySpec`, `DocumentItem`, `RelationSchema`, UTF-8 byte-aligned sentence splitter, compact symbolic prompt/tuple codecs.
- `condense_judge/privacy.py` — `EntityVault` (local alias/span vault + rehydration) and strict `EgressFirewall`.
- `condense_judge/condenser.py` — `LocalOpenAIClient`, `LocalCondenser`, phantom-alias & echo validator, redundancy pruner, anonymized co-occurrence recall guard, telegraphic compressor, and adversarial local zero-claim auditor.
- `condense_judge/router.py` — `FastPathRegistry` (with 5-failure kill switch), `HybridRouter`, and `BatchPacker`.
- `condense_judge/judge.py` — `CloudJudge` ABC, `OpenAICompatibleJudge`, and `RuleBasedMockJudge`.
- `condense_judge/pipeline.py` — End-to-end `HybridPipeline` orchestrating local storage, firewall checks, cloud batching, rehydration, and JSONL telemetry.
- `condense_judge/taguchi.py` — Generalized Taguchi $L_4(2^3)$ S/N analyzer.

## Origin & Attribution

Architecture, compression guards, and benchmark telemetry were developed and validated in [`KnightL1ght/raredx-win-optimizer`](https://github.com/KnightL1ght/raredx-win-optimizer). MIT License.
