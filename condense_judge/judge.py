"""Cloud Judge interface, OpenAI-compatible HTTP client, and deterministic offline mock judge."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any
import urllib.request

from condense_judge.schema import RelationSchema


@dataclass
class JudgeResponse:
    """Structured symbolic lines and accounting telemetry returned by a CloudJudge."""

    slots: dict[str, list[str]]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float


def estimate_tokens(text: str) -> int:
    """Rough ~4 chars/token estimator used when provider omits usage headers."""
    return max(1, (len(text) + 3) // 4) if text else 0


class CloudJudge(ABC):
    """Abstract cloud symbolic judge operating ONLY on firewall-approved anonymized batches."""

    @abstractmethod
    def judge_batch(
        self,
        system_prompt: str,
        batch_payload: str,
        slot_ids: list[str],
        schema: RelationSchema,
    ) -> JudgeResponse:
        """Judge a constant-shape batch of anonymized fact slots."""


class OpenAICompatibleJudge(CloudJudge):
    """Stdlib-only client for OpenAI, Gemini OpenAI-compat, OpenRouter, or vLLM cloud endpoints."""

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4.1-mini",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get(api_key_env, "")
        self.timeout_s = timeout_s

    def judge_batch(
        self,
        system_prompt: str,
        batch_payload: str,
        slot_ids: list[str],
        schema: RelationSchema,
    ) -> JudgeResponse:
        _ = (slot_ids, schema)
        if not self.api_key:
            raise RuntimeError("Missing cloud API key for OpenAICompatibleJudge.")
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": batch_payload},
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        lat_ms = (time.perf_counter() - t0) * 1000.0
        choice = (body.get("choices") or [{}])[0]
        raw_content = (choice.get("message") or {}).get("content") or "{}"
        parsed = json.loads(raw_content)
        slots: dict[str, list[str]] = {}
        for k, v in parsed.items():
            if isinstance(v, list):
                slots[str(k)] = [str(item) for item in v]

        usage = body.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens") or estimate_tokens(system_prompt + "\n" + batch_payload))
        out_tok = int(usage.get("completion_tokens") or estimate_tokens(raw_content))
        tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        return JudgeResponse(
            slots=slots,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            latency_ms=lat_ms,
        )


_NEG_MARKERS = re.compile(
    r"\b(?:no effect|did not|not effective|fails? to|no significant|no obligation|waives?|exempt|prohibit)\b",
    re.IGNORECASE,
)


class RuleBasedMockJudge(CloudJudge):
    """Zero-cost deterministic symbolic judge for offline tests, CI, and interactive demos."""

    def __init__(self, extra_hints: dict[str, tuple[str, dict[str, str]]] | None = None) -> None:
        # Optional map of substring -> (relation_code, default_attrs)
        self.extra_hints = extra_hints or {}

    def _infer_relation_code(self, line: str, schema: RelationSchema) -> tuple[str, dict[str, str]]:
        low = line.lower()
        for phrase, (code, attrs) in self.extra_hints.items():
            if phrase.lower() in low and code in schema.relation_codes:
                return code, dict(attrs)

        keyword_pairs = [
            ("inhibit", "i"),
            ("block", "i"),
            ("suppress", "i"),
            ("activat", "a"),
            ("induc", "a"),
            ("bind", "b"),
            ("modulat", "m"),
            ("treat", "t"),
            ("ameliorat", "t"),
            ("caus", "c"),
            ("mutation", "c"),
            ("obligat", "o"),
            ("shall ", "o"),
            ("must ", "o"),
            ("indemnif", "ind"),
            ("cap", "cap"),
            ("limit", "cap"),
            ("breach", "br"),
            ("violat", "br"),
            ("disclos", "dis"),
            ("expos", "exp"),
            ("mitigat", "mit"),
            ("depend", "dep"),
        ]
        chosen_code = next(iter(schema.relation_codes.keys()))
        for kw, code in keyword_pairs:
            if kw in low and code in schema.relation_codes:
                chosen_code = code
                break

        attrs: dict[str, str] = {}
        for attr_name, code_map in schema.attribute_specs.items():
            first_code = next(iter(code_map.keys()))
            if attr_name in ("e", "effect", "polarity"):
                if "n" in code_map and _NEG_MARKERS.search(low):
                    attrs[attr_name] = "n" if "protective" not in low else "p"
                elif "0" in code_map and ("no effect" in low or "null" in low or "not associated" in low):
                    attrs[attr_name] = "0"
                elif "p" in code_map:
                    attrs[attr_name] = "p"
                else:
                    attrs[attr_name] = first_code
            else:
                attrs[attr_name] = first_code
        return chosen_code, attrs

    def judge_batch(
        self,
        system_prompt: str,
        batch_payload: str,
        slot_ids: list[str],
        schema: RelationSchema,
    ) -> JudgeResponse:
        t0 = time.perf_counter()
        sections = re.split(r"(?m)^===\s*(\S+)\s*===\s*$", batch_payload)
        parsed_slots: dict[str, str] = {}
        for i in range(1, len(sections) - 1, 2):
            parsed_slots[sections[i].strip()] = sections[i + 1].strip()

        slots_out: dict[str, list[str]] = {}
        for sid in slot_ids:
            block = parsed_slots.get(sid, "")
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            header_toks = lines[0].split() if lines else []
            type_by_alias: dict[str, str] = {}
            for tok in header_toks:
                m = re.match(r"^(E\d+)\[?([A-Za-z]+)\]?$", tok)
                if m:
                    type_by_alias[m.group(1)] = m.group(2)

            tuples_for_slot: list[str] = []
            for ln in lines[1:]:
                m = re.match(r"^\[(\d+)\]\s*(.+)$", ln)
                if not m:
                    continue
                sidx, body = m.group(1), m.group(2)
                e_hits = list(dict.fromkeys(re.findall(r"\bE\d+\b", body)))
                if len(e_hits) < 2:
                    continue
                subjs = [a for a in e_hits if type_by_alias.get(a, "") in schema.valid_subject_types] or [e_hits[0]]
                objs = [a for a in e_hits if a != subjs[0] and type_by_alias.get(a, "") in schema.valid_object_types] or [e_hits[1]]
                if subjs[0] == objs[0]:
                    continue
                rc, attrs = self._infer_relation_code(body, schema)
                attr_str = " ".join(attrs[k] for k in schema.attribute_specs if k in attrs)
                line_tok = f"{subjs[0]} {rc} {objs[0]}" + (f" {attr_str}" if attr_str else "") + f" {sidx}"
                tuples_for_slot.append(line_tok)
            slots_out[sid] = tuples_for_slot

        raw_out = json.dumps(slots_out)
        in_tok = estimate_tokens(system_prompt + "\n" + batch_payload)
        out_tok = estimate_tokens(raw_out)
        return JudgeResponse(
            slots=slots_out,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
