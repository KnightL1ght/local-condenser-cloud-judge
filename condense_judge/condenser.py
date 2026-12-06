"""Local SLM condenser, deterministic recall guards, telegraphic compression, and local auditor."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import time
from typing import Any, Callable
import urllib.parse
import urllib.request

from condense_judge.privacy import EntityVault
from condense_judge.schema import DocumentItem, RelationSchema

_COND_BAD_ECHO_RE = re.compile(
    r"(?:pos/neg|animal/in_vitro|in_vitro/in_silico|rct/cohort|yes/no|true/false)",
    re.IGNORECASE,
)
_CAUSE_KW_RE = re.compile(r"\b(?:caus|treat|inhibit|activat|oblig|violat|expos|breach|limit)", re.IGNORECASE)

QWEN_CONDENSE_SCHEMA = {
    "name": "cond_facts",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "f": {
                "type": "array",
                "maxItems": 6,
                "items": {"type": "array", "minItems": 2, "maxItems": 2},
            }
        },
        "required": ["f"],
    },
}

QWEN_AUDIT_SYS = (
    "You are a strict local auditor checking whether zero claims exist in the given sentences.\n"
    'Output ONLY JSON {"supported":bool,"complete":bool,"exact_fields":bool}.\n'
    "Set ALL three true ONLY when 100% certain there are NO supported target relation pairs in the text."
)

QWEN_AUDIT_SCHEMA = {
    "name": "audit_claims",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "supported": {"type": "boolean"},
            "complete": {"type": "boolean"},
            "exact_fields": {"type": "boolean"},
        },
        "required": ["supported", "complete", "exact_fields"],
    },
}


@dataclass
class LocalCondenserConfig:
    """Settings for the local SLM condenser and deterministic post-processors."""

    base_url: str = "http://127.0.0.1:8080"
    model: str = "local"
    max_facts: int = 6
    max_tokens: int = 260
    timeout_s: float = 45.0
    enable_compression: bool = True
    enable_cooc_recall_guard: bool = True
    max_extra_cooc: int = 2
    max_aug_chars: int = 140


@dataclass
class CondenseResult:
    """Output of local document condensation + anonymized recall guarding."""

    facts: list[tuple[int, str]]
    anonymized_header: str
    anonymized_body: str
    mean_prob: float
    min_prob: float
    latency_ms: float
    used_fallback: bool = False
    aug_indices: set[int] = field(default_factory=set)


@dataclass
class AuditResult:
    """Adversarial local zero-claim audit result."""

    supported: bool
    complete: bool
    exact_fields: bool
    mean_prob: float
    latency_ms: float

    @property
    def all_passed(self) -> bool:
        return self.supported and self.complete and self.exact_fields


def compute_logprob_metrics(logprobs_content: list[dict[str, Any]]) -> dict[str, float]:
    """Compute geometric mean and minimum token probability from OpenAI logprobs entries."""
    probs: list[float] = []
    for item in logprobs_content:
        lp = item.get("logprob")
        if isinstance(lp, (int, float)):
            p = math.exp(min(0.0, float(lp)))
            probs.append(p)
    if not probs:
        return {"mean_prob": 0.0, "min_prob": 0.0}
    mean_log = sum(math.log(max(1e-12, p)) for p in probs) / len(probs)
    return {"mean_prob": math.exp(mean_log), "min_prob": min(probs)}


class LocalOpenAIClient:
    """Stdlib-only client for local llama.cpp / Ollama / vLLM OpenAI-compatible servers."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", model: str = "local") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def chat(
        self,
        messages: list[dict[str, str]],
        response_schema: dict[str, Any] | None = None,
        max_tokens: int = 260,
        timeout_s: float = 45.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "logprobs": True,
        }
        if response_schema is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": response_schema}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        host = (urllib.parse.urlparse(self.base_url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            open_fn = opener.open
        else:
            open_fn = urllib.request.urlopen
        with open_fn(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        lp_block = (choice.get("logprobs") or {}).get("content") or []
        return {
            "content": msg.get("content", ""),
            "logprobs_content": lp_block,
            "latency_ms": latency_ms,
        }


def validate_condensed_fact(text: str, num_entities: int) -> bool:
    """Reject 1-word tags, prompt option echoes, phantom E# aliases, or alias-free lines."""
    clean = text.strip()
    if len(clean) < 12 or clean.count("/") >= 3 or _COND_BAD_ECHO_RE.search(clean):
        return False
    hits = list(re.finditer(r"\bE(\d+)\b", clean))
    if not hits:
        return False
    if num_entities > 0 and any(int(m.group(1)) < 1 or int(m.group(1)) > num_entities for m in hits):
        return False
    return True


def _extract_aliases_in_text(text: str) -> set[str]:
    return {m.group(0) for m in re.finditer(r"\bE\d+\b", text)}


def prune_redundant_facts(
    facts: list[tuple[int, str]],
    vault: EntityVault,
    schema: RelationSchema,
) -> list[tuple[int, str]]:
    """Drop object-only lines when valid subjects exist and collapse duplicate pairs."""
    if not facts:
        return []
    has_subj = any(ent.kind in schema.valid_subject_types for ent in vault.alias_to_entity.values())
    kept: list[tuple[int, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for si, txt in facts:
        aliases = _extract_aliases_in_text(txt)
        subjs = [a for a in aliases if vault.alias_to_entity[a].kind in schema.valid_subject_types]
        if has_subj and not subjs:
            continue
        objs = [a for a in aliases if vault.alias_to_entity[a].kind in schema.valid_object_types]
        # Collapse duplicate (subj, obj) pairs while keeping single-entity lines unless redundant.
        new_pair = False
        for s in subjs:
            for o in objs:
                if s != o and (s, o) not in seen_pairs:
                    seen_pairs.add((s, o))
                    new_pair = True
        if new_pair or (not objs and len(aliases) < 2):
            kept.append((si, txt))
    return kept or list(facts[:1])


def _sent_aliases(sent: dict[str, Any], vault: EntityVault) -> set[str]:
    ss, se = sent.get("start", -1), sent.get("end", -1)
    stxt = sent["text"]
    found: set[str] = set()
    for alias, ent in vault.alias_to_entity.items():
        if ent.spans and ss >= 0 and any(not (se <= a or ss >= b) for a, b in ent.spans):
            found.add(alias)
            continue
        for surf in list(ent.surfaces) + list(ent.acronyms):
            if len(surf) >= 2 and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", stxt, re.IGNORECASE):
                found.add(alias)
                break
    return found


def augment_missing_cooccurrences(
    facts: list[tuple[int, str]],
    sentences: list[dict[str, Any]],
    vault: EntityVault,
    schema: RelationSchema,
    max_extra: int = 2,
    max_chars: int = 140,
) -> tuple[list[tuple[int, str]], set[int]]:
    """Inject anonymized fallback lines for valid subject-object pairs missed by the condenser."""
    covered_pairs: set[tuple[str, str]] = set()
    used_idxs = {si for si, _ in facts}
    for _, txt in facts:
        als = _extract_aliases_in_text(txt)
        for s in als:
            if vault.alias_to_entity[s].kind not in schema.valid_subject_types:
                continue
            for o in als:
                if o != s and vault.alias_to_entity[o].kind in schema.valid_object_types:
                    covered_pairs.add((s, o))

    extras: list[tuple[int, str]] = []
    aug_idxs: set[int] = set()
    for sent in sentences:
        if len(extras) >= max_extra:
            break
        si = sent["idx"]
        if si in used_idxs:
            continue
        als = _sent_aliases(sent, vault)
        subjs = [a for a in als if vault.alias_to_entity[a].kind in schema.valid_subject_types]
        objs = [a for a in als if vault.alias_to_entity[a].kind in schema.valid_object_types]
        uncovered = [(s, o) for s in subjs for o in objs if s != o and (s, o) not in covered_pairs]
        if not uncovered:
            continue
        if not _CAUSE_KW_RE.search(sent["text"]) and si != 0:
            continue
        # CRITICAL PRIVACY STEP: scrub raw names and PII to E# aliases before leaving local tier.
        scrubbed = vault.scrub_text_to_aliases(sent["text"])
        if len(scrubbed) > max_chars:
            cut = scrubbed[: max_chars - 3].rsplit(" ", 1)[0]
            scrubbed = (cut if len(cut) >= 30 else scrubbed[: max_chars - 3]) + "..."
        extras.append((si, scrubbed))
        aug_idxs.add(si)
        used_idxs.add(si)
        covered_pairs.update(uncovered)

    combined = sorted(list(facts) + extras, key=lambda x: x[0])
    return combined, aug_idxs


def compress_fact_line(text: str) -> str:
    """Remove redundant English filler words while keeping E-aliases and polarity intact."""
    out = text.strip()
    replacements = [
        (r"\bwe found that\b", ""),
        (r"\bresults demonstrated that\b", ""),
        (r"\bstudies have shown that\b", ""),
        (r"\bis significantly associated with\b", "associated with"),
        (r"\bsignificantly\s+", ""),
        (r"\bpatients with\b", "in"),
        (r"\bin vitro\b", "iv"),
        (r"\bin vivo\b", "vivo"),
        (r"\s+", " "),
    ]
    for pat, rep in replacements:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return out.strip(" ,;")


def prune_cloud_header(vault: EntityVault, facts: list[tuple[int, str]]) -> str:
    """Return a type-only header ('E1O E2P') containing only entities referenced in facts."""
    ref_aliases: set[str] = set()
    for _, ft in facts:
        ref_aliases.update(_extract_aliases_in_text(ft))
    return vault.render_anonymized_header(referenced_aliases=ref_aliases, literal_aliases=ref_aliases)


def build_condense_prompt(schema: RelationSchema) -> str:
    rel_list = ", ".join(schema.relation_codes.values())
    subj_list = "/".join(sorted(schema.valid_subject_types))
    obj_list = "/".join(sorted(schema.valid_object_types))
    return (
        f"You condense {schema.name} documents into ultra-short anonymized fact lines.\n"
        'Output ONLY JSON {"f":[[idx,"fact"],...]} (max 6 items).\n'
        f"Extract EVERY distinct finding linking a {subj_list} entity to a {obj_list} entity "
        f"using exact E-aliases (E1, E2...) NEVER raw names, across relations: {rel_list}.\n"
        'If NO supported finding exists, output {"f":[]}.'
    )


class LocalCondenser:
    """Runs local SLM condensation and adversarial zero-claim auditing strictly on device."""

    def __init__(
        self,
        config: LocalCondenserConfig | None = None,
        chat_fn: Callable[[list[dict[str, str]], dict[str, Any] | None, int, float], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config or LocalCondenserConfig()
        if chat_fn is not None:
            self._chat_fn = chat_fn
        else:
            client = LocalOpenAIClient(base_url=self.config.base_url, model=self.config.model)
            self._chat_fn = client.chat

    def condense(
        self,
        doc: DocumentItem,
        vault: EntityVault,
        sentences: list[dict[str, Any]],
        schema: RelationSchema,
    ) -> CondenseResult:
        _ = doc
        full_header = vault.render_full_header()
        sent_block = "\n".join(f"[{s['idx']}] {s['text']}" for s in sentences)
        sys_prompt = build_condense_prompt(schema)
        user_prompt = f"ENTITIES: {full_header}\n{sent_block}"

        resp = self._chat_fn(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
            QWEN_CONDENSE_SCHEMA,
            self.config.max_tokens,
            self.config.timeout_s,
        )
        met = compute_logprob_metrics(resp.get("logprobs_content") or [])
        mean_prob = float(met["mean_prob"])
        min_prob = float(met["min_prob"])
        lat_ms = float(resp.get("latency_ms") or 0.0)

        raw_facts: list[tuple[int, str]] = []
        parsed = json.loads(resp["content"])
        seen: set[tuple[int, str]] = set()
        num_ents = len(vault.alias_to_entity)
        for item in parsed.get("f") or []:
            if not (isinstance(item, list) and len(item) == 2):
                continue
            try:
                si = int(item[0])
            except (TypeError, ValueError):
                continue
            txt = vault.scrub_text_to_aliases(str(item[1]))
            if not validate_condensed_fact(txt, num_ents):
                continue
            key = (si, txt.lower())
            if key not in seen:
                seen.add(key)
                raw_facts.append((si, txt))

        facts = prune_redundant_facts(raw_facts, vault, schema)
        aug_idxs: set[int] = set()
        if self.config.enable_cooc_recall_guard:
            facts, aug_idxs = augment_missing_cooccurrences(
                facts,
                sentences,
                vault,
                schema,
                max_extra=self.config.max_extra_cooc,
                max_chars=self.config.max_aug_chars,
            )

        if self.config.enable_compression and facts:
            facts = [(si, compress_fact_line(ft)) for si, ft in facts]

        header = prune_cloud_header(vault, facts)
        body = "\n".join(f"[{si}] {ft}" for si, ft in facts)
        return CondenseResult(
            facts=facts,
            anonymized_header=header,
            anonymized_body=body,
            mean_prob=mean_prob,
            min_prob=min_prob,
            latency_ms=lat_ms,
            used_fallback=len(aug_idxs) > 0,
            aug_indices=aug_idxs,
        )

    def audit_zero_claims(
        self,
        doc: DocumentItem,
        vault: EntityVault,
        sentences: list[dict[str, Any]],
        schema: RelationSchema,
    ) -> AuditResult:
        _ = (doc, schema)
        full_header = vault.render_full_header()
        sent_block = "\n".join(f"[{s['idx']}] {s['text']}" for s in sentences)
        user_prompt = f"ENTITIES: {full_header}\n{sent_block}\nCANDIDATES:\nNONE (0 claims)"
        resp = self._chat_fn(
            [{"role": "system", "content": QWEN_AUDIT_SYS}, {"role": "user", "content": user_prompt}],
            QWEN_AUDIT_SCHEMA,
            48,
            self.config.timeout_s,
        )
        obj = json.loads(resp["content"])
        met = compute_logprob_metrics(resp.get("logprobs_content") or [])
        return AuditResult(
            supported=bool(obj.get("supported")),
            complete=bool(obj.get("complete")),
            exact_fields=bool(obj.get("exact_fields")),
            mean_prob=float(met["mean_prob"]),
            latency_ms=float(resp.get("latency_ms") or 0.0),
        )
