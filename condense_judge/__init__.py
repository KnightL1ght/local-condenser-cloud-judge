"""General-purpose Hybrid Local-Condenser + Cloud-Judge LLM framework."""

from condense_judge.condenser import (
    AuditResult,
    CondenseResult,
    LocalCondenser,
    LocalCondenserConfig,
    LocalOpenAIClient,
    augment_missing_cooccurrences,
    compress_fact_line,
    prune_cloud_header,
    prune_redundant_facts,
    validate_condensed_fact,
)
from condense_judge.judge import CloudJudge, JudgeResponse, OpenAICompatibleJudge, RuleBasedMockJudge
from condense_judge.pipeline import BatchResult, DocumentResult, HybridPipeline
from condense_judge.privacy import EgressAudit, EgressFirewall, EgressViolationError, EntityVault
from condense_judge.router import (
    BatchPacker,
    FastPathRegistry,
    FastPathRule,
    HybridRouter,
    RouteDecision,
    RouterConfig,
)
from condense_judge.schema import (
    DocumentItem,
    EntitySpec,
    RelationSchema,
    ResolvedJudgment,
    SymbolicJudgment,
    decode_symbolic_judgments,
    encode_compact_system_prompt,
    split_sentences_byte_aligned,
)
from condense_judge.taguchi import analyze_taguchi, sn_larger_is_better

__all__ = [
    "AuditResult",
    "BatchPacker",
    "BatchResult",
    "CloudJudge",
    "CondenseResult",
    "DocumentItem",
    "DocumentResult",
    "EgressAudit",
    "EgressFirewall",
    "EgressViolationError",
    "EntitySpec",
    "EntityVault",
    "FastPathRegistry",
    "FastPathRule",
    "HybridPipeline",
    "HybridRouter",
    "JudgeResponse",
    "LocalCondenser",
    "LocalCondenserConfig",
    "LocalOpenAIClient",
    "OpenAICompatibleJudge",
    "RelationSchema",
    "ResolvedJudgment",
    "RouteDecision",
    "RouterConfig",
    "RuleBasedMockJudge",
    "SymbolicJudgment",
    "analyze_taguchi",
    "augment_missing_cooccurrences",
    "compress_fact_line",
    "decode_symbolic_judgments",
    "encode_compact_system_prompt",
    "prune_cloud_header",
    "prune_redundant_facts",
    "sn_larger_is_better",
    "split_sentences_byte_aligned",
    "validate_condensed_fact",
]
