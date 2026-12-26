"""Strictly typed IR, failure taxonomy, shrink results, template audits, and benchmark models."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ProtocolFamily(StrEnum):
    """Supported open-model tool-calling wire protocols."""

    HERMES = "hermes"
    QWEN3_XML = "qwen3_xml"
    LLAMA3_JSON = "llama3_json"
    DEEPSEEK = "deepseek"
    MISTRAL = "mistral"


class PartitionMode(StrEnum):
    """Explicitly labeled streaming chunk-partitioning strategies (never over-claimed)."""

    EXHAUSTIVE = "exhaustive"  # True 2^(L-1) enumeration (ONLY for bounded short inputs L <= 12)
    ADVERSARIAL_BOUNDARY = (
        "adversarial_boundary"  # Delimiters, coalesced super-chunks, UTF-8 byte splits, ±1 cuts
    )
    TOKENIZER_REALIZABLE = (
        "tokenizer_realizable"  # Splits restricted strictly to tokenizer token boundaries
    )
    SEEDED_RANDOM = "seeded_random"  # Deterministic seeded random chunk partitions


class FailureKind(StrEnum):
    """Exact deterministic failure taxonomy for streaming parsers & chat templates."""

    NONE = "none"
    DROPPED_TOOL_CALL = "dropped_tool_call"
    DUPLICATED_TOOL_CALL = "duplicated_tool_call"
    TOOL_NAME_MISMATCH = "tool_name_mismatch"
    ARGUMENT_TYPE_COERCION = "argument_type_coercion"
    ARGUMENT_VALUE_CORRUPTION = "argument_value_corruption"
    DUPLICATE_KEY_LOSS = "duplicate_key_loss"
    CONTENT_TEXT_LEAK = "content_text_leak"
    REASONING_TEXT_CORRUPTION = "reasoning_text_corruption"
    UTF8_BOUNDARY_CORRUPTION = "utf8_boundary_corruption"
    PREMATURE_OR_MISSING_FLUSH = "premature_or_missing_flush"
    NON_PROGRESS_LOOP = "non_progress_loop"
    PARSER_EXCEPTION = "parser_exception"
    FORMAT_AMBIGUOUS = "format_ambiguous"
    # Template / BPE / Prefix failure classes
    PREFIX_MONOTONICITY_HAZARD = "prefix_monotonicity_hazard"
    BPE_SPECIAL_TOKEN_FRAGMENTED = "bpe_special_token_fragmented"
    BPE_BOUNDARY_FUSION = "bpe_boundary_fusion"
    BPE_ROLE_SMUGGLING = "bpe_role_smuggling"
    TEMPLATE_MISSING_TURN_CLOSER = "template_missing_turn_closer"
    TEMPLATE_MINJA_INCOMPATIBLE = "template_minja_incompatible"
    TEMPLATE_SANDBOX_VIOLATION = "template_sandbox_violation"


class ToolCallIR(BaseModel):
    """Canonical representation of one parsed tool call (IDs normalized during semantic compare)."""

    ordinal: int = 0
    name: str
    arguments_json: str  # Exact RFC 8259 JSON string (re-parsed via lossless JsonValue AST!)
    call_id: str | None = None
    completed: bool = True


class ParsedTurnIR(BaseModel):
    """Canonical semantic meaning of one assistant turn (reasoning + text + ordered tool calls)."""

    reasoning: str = ""
    content: str = ""
    tool_calls: list[ToolCallIR] = Field(default_factory=list)


class ShrinkResult(BaseModel):
    """Outcome of cut-set Zeller ``ddmin`` chunk-boundary minimization."""

    original_chunk_count: int
    minimized_chunk_count: int
    original_cuts: list[int] = Field(default_factory=list)
    minimized_cuts: list[int] = Field(default_factory=list)
    minimized_chunks_repr: list[str] = Field(default_factory=list)
    shrink_ratio: float
    is_one_minimal: bool
    ddmin_tests_executed: int


class DifferentialFailure(BaseModel):
    """One verified parser conformance or stream-vs-batch failure with minimized witness."""

    case_id: str
    protocol: ProtocolFamily
    oracle: str  # "round_trip_ir" | "stream_vs_batch" | "resource_guard"
    partition_mode: PartitionMode
    tokenizer_realizable: bool = True
    failure_kind: FailureKind
    summary: str
    wire_bytes_len: int
    expected_calls: int
    actual_calls: int
    shrink: ShrinkResult | None = None
    reproducer_path: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class FuzzReport(BaseModel):
    """Aggregated report from running differential fuzzing on one parser adapter."""

    parser_name: str
    protocol: ProtocolFamily
    passed: bool
    cases_tested: int
    streams_executed: int
    failures_found: int
    format_ambiguous_count: int = 0
    duration_ms: float
    streams_per_sec: float
    failures: list[DifferentialFailure] = Field(default_factory=list)


class TemplateAuditFinding(BaseModel):
    """Single finding from prefix monotonicity, BPE boundary, or Jinja AST dialect audit."""

    check_id: str
    passed: bool
    severity: str  # "critical" | "high" | "warning" | "info"
    failure_kind: FailureKind = FailureKind.NONE
    summary: str
    jinja_ast_nodes: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)


class TemplateAuditReport(BaseModel):
    """Combined template audit report (prefix monotonicity + BPE + Jinja AST dialect)."""

    template_name: str
    passed: bool
    has_hazards: bool
    findings: list[TemplateAuditFinding] = Field(default_factory=list)
    duration_ms: float = 0.0


class BenchCaseResult(BaseModel):
    """Single case result inside TurnFuzzBench."""

    case_id: str
    category: str  # "parser_bug" | "template_bug" | "clean_parser" | "clean_template"
    expected_bug: bool
    expected_failure_kinds: list[FailureKind] = Field(default_factory=list)
    detected_bug: bool
    detected_failure_kinds: list[FailureKind] = Field(default_factory=list)
    unexpected_failure_kinds: list[FailureKind] = Field(default_factory=list)
    exact_match: bool
    streams_executed: int = 0
    shrink_ratio: float | None = None
    duration_ms: float = 0.0
    description: str = ""


class BenchSummary(BaseModel):
    """Complete TurnFuzzBench measurement summary."""

    total_cases: int
    bug_cases: int
    clean_cases: int
    true_positives: int
    false_negatives: int
    true_negatives: int
    false_positives: int
    recall: float
    false_positive_rate: float
    exact_failure_kind_accuracy: float
    total_unexpected_diagnoses: int
    total_streams_executed: int
    overall_streams_per_sec: float
    mean_shrink_ratio: float | None
    total_duration_ms: float
    cases: list[BenchCaseResult] = Field(default_factory=list)
