"""Domain-agnostic schema definitions, UTF-8 sentence splitting, and symbolic tuple codecs."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

SENT_SPLIT_RE = re.compile(
    r"(?<!\bvs\.)(?<!\bVS\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bal\.)"
    r"(?<!\bFig\.)(?<!\bfig\.)(?<!\bDr\.)(?<!\bNo\.)(?<!\bInc\.)"
    r"(?<!\bLtd\.)(?<!\bCorp\.)(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)"
    r"(?<=[.!?])\s+|"
    r"(?<![\s(][a-z]\.)(?<=[A-Za-z0-9)][.!?])(?=[A-Z][a-z])|\n+"
)


@dataclass
class EntitySpec:
    """An entity mentioned in a local document, mapped locally to an ID and surfaces."""

    entity_id: str
    kind: str
    surfaces: list[str]
    acronyms: list[str] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class DocumentItem:
    """A document stored strictly on the local machine."""

    doc_id: str
    text: str
    entities: list[EntitySpec]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RelationSchema:
    """Compact symbolic schema defining allowed entity types, relations, and attributes."""

    name: str
    entity_type_codes: dict[str, str]
    relation_codes: dict[str, str]
    valid_subject_types: set[str]
    valid_object_types: set[str]
    attribute_specs: dict[str, dict[str, str]] = field(default_factory=dict)
    relation_object_rules: dict[str, set[str]] = field(default_factory=dict)


@dataclass
class SymbolicJudgment:
    """A cloud-returned judgment still expressed strictly in symbolic aliases."""

    subject_alias: str
    relation: str
    object_alias: str
    attributes: dict[str, str]
    sentence_idx: int


@dataclass
class ResolvedJudgment:
    """A locally rehydrated judgment with canonical IDs and exact document byte spans."""

    subject_id: str
    relation: str
    object_id: str
    attributes: dict[str, str]
    sentence_idx: int
    quote: str
    quote_byte_span: tuple[int, int]


def split_sentences_byte_aligned(text: str) -> list[dict[str, Any]]:
    """Split text into sentences preserving exact UTF-8 byte offsets [start, end)."""
    if not text:
        return []
    n = len(text)
    spans_c: list[tuple[int, int]] = []
    cur = 0
    for m in SENT_SPLIT_RE.finditer(text):
        if m.start() > cur:
            spans_c.append((cur, m.start()))
        cur = m.end()
    if cur < n:
        spans_c.append((cur, n))

    sents: list[dict[str, Any]] = []
    for cs, ce in spans_c:
        while cs < ce and text[cs].isspace():
            cs += 1
        while ce > cs and text[ce - 1].isspace():
            ce -= 1
        if cs >= ce:
            continue
        sb = len(text[:cs].encode("utf-8"))
        seg = text[cs:ce]
        eb = sb + len(seg.encode("utf-8"))
        sents.append({"idx": len(sents), "start": sb, "end": eb, "text": seg})
    return sents


def encode_compact_system_prompt(schema: RelationSchema) -> str:
    """Generate an ultra-compact symbolic judge system prompt from any RelationSchema."""
    rel_desc = " ".join(f"{code}={name}" for code, name in schema.relation_codes.items())
    subj_desc = "/".join(sorted(schema.valid_subject_types))
    obj_desc = "/".join(sorted(schema.valid_object_types))
    attr_parts: list[str] = []
    for attr_name, code_map in schema.attribute_specs.items():
        codes = "/".join(code_map.keys())
        attr_parts.append(f"{attr_name}:{codes}")
    attr_tail = (" " + " ".join(attr_parts)) if attr_parts else ""
    attr_tuple = (" " + " ".join(schema.attribute_specs.keys())) if schema.attribute_specs else ""
    return (
        f'ONLY JSON {{"1":["S r O{attr_tuple} idx"]}} ([]=none). '
        f"S:{subj_desc}; O:{obj_desc}; O!=S. "
        f"r:{rel_desc}.{attr_tail}"
    )


def _expand_token(token: str, code_map: dict[str, str]) -> str:
    clean = token.strip("[](){}").strip()
    if clean in code_map:
        return code_map[clean]
    if clean in code_map.values():
        return clean
    return clean


def decode_symbolic_judgments(
    raw_lines: list[str],
    schema: RelationSchema,
) -> list[SymbolicJudgment]:
    """Parse compact symbolic lines like 'E1 c E2 p 0' or 'E1 c E2 [p] 0' cleanly."""
    attr_names = list(schema.attribute_specs.keys())
    judgments: list[SymbolicJudgment] = []
    for line in raw_lines:
        if not isinstance(line, str):
            continue
        parts = [p.strip("[]") for p in line.strip().split() if p.strip("[]")]
        if len(parts) < 4:
            continue
        subj_alias, rel_tok, obj_alias = parts[0], parts[1], parts[2]
        if not re.fullmatch(r"E\d+", subj_alias) or not re.fullmatch(r"E\d+", obj_alias):
            continue
        if subj_alias == obj_alias:
            continue
        relation = _expand_token(rel_tok, schema.relation_codes)

        # Find sentence index at the tail (or scan backward for integer token)
        sent_idx = 0
        middle = parts[3:]
        if middle and re.fullmatch(r"-?\d+", middle[-1]):
            sent_idx = int(middle[-1])
            middle = middle[:-1]

        attributes: dict[str, str] = {}
        for idx, attr_name in enumerate(attr_names):
            code_map = schema.attribute_specs[attr_name]
            if idx < len(middle):
                attributes[attr_name] = _expand_token(middle[idx], code_map)

        judgments.append(
            SymbolicJudgment(
                subject_alias=subj_alias,
                relation=relation,
                object_alias=obj_alias,
                attributes=attributes,
                sentence_idx=sent_idx,
            )
        )
    return judgments
