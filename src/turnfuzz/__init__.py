"""TurnFuzz: Model-free differential fuzzer, cut-set ddmin chunk shrinker, and chat-template/prefix auditor."""

from turnfuzz.bench.suite import run_benchmark
from turnfuzz.engine.compare import ComparisonResult, compare_turns
from turnfuzz.engine.fuzzer import CorpusCase, build_adversarial_corpus, fuzz_adapter
from turnfuzz.engine.reproducer import generate_reproducer_source, write_reproducer
from turnfuzz.engine.shrinker import shrink_cuts_ddmin
from turnfuzz.ir.json_ast import (
    JArray,
    JBool,
    JFloat,
    JInt,
    JNull,
    JObject,
    JsonParseError,
    JsonValue,
    JString,
    json_values_equal_strict,
    parse_json_lossless,
    serialize_json_lossless,
)
from turnfuzz.ir.models import (
    BenchCaseResult,
    BenchSummary,
    DifferentialFailure,
    FailureKind,
    FuzzReport,
    ParsedTurnIR,
    PartitionMode,
    ProtocolFamily,
    ShrinkResult,
    TemplateAuditFinding,
    TemplateAuditReport,
    ToolCallIR,
)
from turnfuzz.parsers.base import (
    NonProgressLoopError,
    ResourceGuardConfig,
    StreamingParserAdapter,
    StreamSession,
    load_adapter,
    run_stream_guarded,
)
from turnfuzz.parsers.reference import (
    ReferenceParserAdapter,
    encode_turn,
    is_format_ambiguous,
)
from turnfuzz.templates.bpe_audit import SimulatedBPETokenizer, audit_bpe_boundaries
from turnfuzz.templates.dialect_audit import audit_template_dialect
from turnfuzz.templates.prefix_auditor import audit_template_full, audit_template_prefix

__version__ = "0.1.0"

__all__ = [
    "BenchCaseResult",
    "BenchSummary",
    "ComparisonResult",
    "CorpusCase",
    "DifferentialFailure",
    "FailureKind",
    "FuzzReport",
    "JArray",
    "JBool",
    "JFloat",
    "JInt",
    "JNull",
    "JObject",
    "JString",
    "JsonParseError",
    "JsonValue",
    "NonProgressLoopError",
    "ParsedTurnIR",
    "PartitionMode",
    "ProtocolFamily",
    "ReferenceParserAdapter",
    "ResourceGuardConfig",
    "ShrinkResult",
    "SimulatedBPETokenizer",
    "StreamSession",
    "StreamingParserAdapter",
    "TemplateAuditFinding",
    "TemplateAuditReport",
    "ToolCallIR",
    "__version__",
    "audit_bpe_boundaries",
    "audit_template_dialect",
    "audit_template_full",
    "audit_template_prefix",
    "build_adversarial_corpus",
    "compare_turns",
    "encode_turn",
    "fuzz_adapter",
    "generate_reproducer_source",
    "is_format_ambiguous",
    "json_values_equal_strict",
    "load_adapter",
    "parse_json_lossless",
    "run_benchmark",
    "run_stream_guarded",
    "serialize_json_lossless",
    "shrink_cuts_ddmin",
    "write_reproducer",
]
