"""Streaming parser adapter protocol, reference parsers, and defect mutants."""

from turnfuzz.parsers.base import (
    NonProgressLoopError,
    ResourceGuardConfig,
    StreamingParserAdapter,
    StreamSession,
    load_adapter,
    run_stream_guarded,
)
from turnfuzz.parsers.mutants import MUTANT_METADATA, MUTANT_REGISTRY, get_mutant_adapter
from turnfuzz.parsers.reference import (
    ReferenceParserAdapter,
    encode_turn,
    is_format_ambiguous,
)

__all__ = [
    "MUTANT_METADATA",
    "MUTANT_REGISTRY",
    "NonProgressLoopError",
    "ReferenceParserAdapter",
    "ResourceGuardConfig",
    "StreamSession",
    "StreamingParserAdapter",
    "encode_turn",
    "get_mutant_adapter",
    "is_format_ambiguous",
    "load_adapter",
    "run_stream_guarded",
]
