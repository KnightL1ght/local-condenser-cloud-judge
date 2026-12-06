"""Privacy vault and strict EgressFirewall ensuring raw data never leaves local storage."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable

from condense_judge.schema import (
    DocumentItem,
    EntitySpec,
    RelationSchema,
    ResolvedJudgment,
    SymbolicJudgment,
)

DEFAULT_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone": re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    "windows_path": re.compile(r"\b[A-Za-z]:\\(?:[^\\\s\"']+\\)+[^\\\s\"']*"),
    "posix_home_path": re.compile(r"(?<!\w)/(?:Users|home|var|etc|tmp)/[^\s\"']+"),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}


class EgressViolationError(RuntimeError):
    """Raised when an outbound payload would leak raw document text, entity names, or PII."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        summary = "; ".join(violations[:5])
        if len(violations) > 5:
            summary += f" (+{len(violations) - 5} more)"
        super().__init__(f"EgressFirewall blocked outbound payload: {summary}")


@dataclass
class EgressAudit:
    """Verification report for a single outbound cloud payload."""

    doc_id: str
    raw_bytes: int
    egress_bytes: int
    compression_ratio: float
    entities_anonymized: int
    pii_patterns_checked: int
    passed: bool
    violations: list[str] = field(default_factory=list)


class EntityVault:
    """Holds the bidirectional alias <-> entity mapping strictly on local storage."""

    def __init__(self, doc: DocumentItem, schema: RelationSchema) -> None:
        self.doc = doc
        self.schema = schema
        self.alias_to_entity: dict[str, EntitySpec] = {}
        self.id_to_alias: dict[str, str] = {}
        self.alias_to_type_code: dict[str, str] = {}

        for idx, ent in enumerate(doc.entities, start=1):
            alias = f"E{idx}"
            tcode = schema.entity_type_codes.get(ent.kind, ent.kind[:1].upper() or "E")
            self.alias_to_entity[alias] = ent
            self.id_to_alias[ent.entity_id] = alias
            self.alias_to_type_code[alias] = tcode

    def aliases(self) -> list[str]:
        return list(self.alias_to_entity.keys())

    def render_full_header(self) -> str:
        """Render entity table WITH raw labels for the LOCAL condenser only."""
        parts: list[str] = []
        for alias, ent in self.alias_to_entity.items():
            tcode = self.alias_to_type_code[alias]
            label = ent.surfaces[0] if ent.surfaces else ent.entity_id
            parts.append(f"{alias}[{tcode}]:{label}")
        return " ".join(parts)

    def render_anonymized_header(
        self,
        referenced_aliases: set[str] | None = None,
        literal_aliases: set[str] | None = None,
        require_label_aliases: set[str] | None = None,
    ) -> str:
        """Render type-only entity tags ('E1O E2P') with ZERO raw names for cloud egress."""
        ref = referenced_aliases if referenced_aliases is not None else set(self.alias_to_entity)
        lit = literal_aliases if literal_aliases is not None else set(self.alias_to_entity)
        # Never leak raw entity labels on the wire; even non-literal aliases stay type-only.
        _ = require_label_aliases
        kept = [a for a in self.alias_to_entity if a in ref]
        if not kept:
            kept = list(self.alias_to_entity.keys())
        out: list[str] = []
        for alias in kept:
            tcode = self.alias_to_type_code[alias]
            if alias in lit:
                out.append(f"{alias}{tcode}")
            else:
                out.append(f"{alias}[{tcode}]")
        return " ".join(out)

    def scrub_text_to_aliases(
        self,
        text: str,
        pii_patterns: dict[str, re.Pattern[str]] | None = None,
    ) -> str:
        """Replace all raw entity surfaces/acronyms with E# aliases and redact PII."""
        patterns = pii_patterns if pii_patterns is not None else DEFAULT_PII_PATTERNS
        out = text
        # Redact PII patterns first so email domains/paths don't partially remain.
        for pat in patterns.values():
            out = pat.sub("[REDACTED]", out)

        # Build surface -> alias pairs sorted longest-first to avoid partial replacements.
        pairs: list[tuple[str, str]] = []
        for alias, ent in self.alias_to_entity.items():
            for surf in list(ent.surfaces) + list(ent.acronyms):
                s_clean = surf.strip()
                if len(s_clean) >= 2:
                    pairs.append((s_clean, alias))
        pairs.sort(key=lambda x: len(x[0]), reverse=True)

        for surface, alias in pairs:
            escaped = re.escape(surface)
            pat = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
            out = pat.sub(alias, out)
        return out

    def rehydrate_judgments(
        self,
        judgments: list[SymbolicJudgment],
        sentences: list[dict],
    ) -> list[ResolvedJudgment]:
        """Map symbolic E# judgments back to canonical IDs and exact local quote byte spans."""
        sent_by_idx = {s["idx"]: s for s in sentences}
        resolved: list[ResolvedJudgment] = []
        for j in judgments:
            subj = self.alias_to_entity.get(j.subject_alias)
            obj = self.alias_to_entity.get(j.object_alias)
            if subj is None or obj is None:
                continue
            sent = sent_by_idx.get(j.sentence_idx)
            if sent is None and sentences:
                sent = sentences[0]
            quote = sent["text"] if sent else ""
            span = (sent["start"], sent["end"]) if sent else (0, 0)
            resolved.append(
                ResolvedJudgment(
                    subject_id=subj.entity_id,
                    relation=j.relation,
                    object_id=obj.entity_id,
                    attributes=dict(j.attributes),
                    sentence_idx=sent["idx"] if sent else j.sentence_idx,
                    quote=quote,
                    quote_byte_span=span,
                )
            )
        return resolved


class EgressFirewall:
    """Hard verification boundary blocking raw text, entity names, or PII from leaving storage."""

    def __init__(
        self,
        strict: bool = True,
        min_entity_len: int = 3,
        max_verbatim_window: int = 45,
        custom_patterns: dict[str, re.Pattern[str]] | None = None,
    ) -> None:
        self.strict = strict
        self.min_entity_len = min_entity_len
        self.max_verbatim_window = max_verbatim_window
        self.patterns: dict[str, re.Pattern[str]] = dict(DEFAULT_PII_PATTERNS)
        if custom_patterns:
            self.patterns.update(custom_patterns)

    def _check_entity_leaks(self, vault: EntityVault, outgoing_text: str) -> list[str]:
        violations: list[str] = []
        for alias, ent in vault.alias_to_entity.items():
            terms: Iterable[str] = list(ent.surfaces) + list(ent.acronyms)
            for term in terms:
                clean = term.strip()
                if len(clean) < self.min_entity_len:
                    continue
                if re.search(rf"(?<!\w){re.escape(clean)}(?!\w)", outgoing_text, re.IGNORECASE):
                    violations.append(f"entity_leak:{alias}:{clean}")
                    break
        return violations

    def _check_pii_leaks(self, outgoing_text: str) -> list[str]:
        violations: list[str] = []
        for name, pat in self.patterns.items():
            if pat.search(outgoing_text):
                violations.append(f"pii_leak:{name}")
        return violations

    def _check_verbatim_leaks(self, raw_text: str, outgoing_text: str) -> list[str]:
        w = self.max_verbatim_window
        if len(raw_text) < w or len(outgoing_text) < w:
            return []
        norm_raw = re.sub(r"\s+", " ", raw_text).strip().lower()
        norm_out = re.sub(r"\s+", " ", outgoing_text).strip().lower()
        if len(norm_raw) < w or len(norm_out) < w:
            return []
        # Sliding 45-char window check against normalized raw source text.
        step = max(1, w // 3)
        for start in range(0, len(norm_raw) - w + 1, step):
            chunk = norm_raw[start : start + w]
            if len(re.sub(r"[^a-z0-9]", "", chunk)) < 25:
                continue
            if chunk in norm_out:
                return [f"raw_text_leak:substring_{w}c"]
        return []

    def inspect_packet(
        self,
        doc: DocumentItem,
        vault: EntityVault,
        outgoing_text: str,
    ) -> EgressAudit:
        """Verify that outgoing_text contains zero raw entity names, PII, or raw prose windows."""
        violations: list[str] = []
        violations.extend(self._check_entity_leaks(vault, outgoing_text))
        violations.extend(self._check_pii_leaks(outgoing_text))
        violations.extend(self._check_verbatim_leaks(doc.text, outgoing_text))

        raw_bytes = len(doc.text.encode("utf-8"))
        egress_bytes = len(outgoing_text.encode("utf-8"))
        ratio = round(raw_bytes / max(1, egress_bytes), 2)
        audit = EgressAudit(
            doc_id=doc.doc_id,
            raw_bytes=raw_bytes,
            egress_bytes=egress_bytes,
            compression_ratio=ratio,
            entities_anonymized=len(vault.alias_to_entity),
            pii_patterns_checked=len(self.patterns),
            passed=len(violations) == 0,
            violations=violations,
        )
        if self.strict and not audit.passed:
            raise EgressViolationError(violations)
        return audit
