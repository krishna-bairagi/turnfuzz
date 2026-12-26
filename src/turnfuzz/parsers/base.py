"""Streaming parser adapter protocol, resource-safety execution guard, and dynamic loader."""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from turnfuzz.ir.models import FailureKind, ParsedTurnIR, ProtocolFamily


class NonProgressLoopError(RuntimeError):
    """Raised when a streaming parser spins without advancing cursor or consuming input."""


class ResourceLimitExceededError(RuntimeError):
    """Raised when a streaming parser exceeds step, wall-time, or output-byte budgets."""

    def __init__(
        self, message: str, failure_kind: FailureKind = FailureKind.NON_PROGRESS_LOOP
    ) -> None:
        super().__init__(message)
        self.failure_kind = failure_kind


@dataclass(frozen=True)
class ResourceGuardConfig:
    """Resource bounds preventing buggy streaming parsers from hanging CI or exhausting RAM."""

    max_wall_ms: float = 500.0
    max_output_bytes: int = 1_048_576
    max_chunks: int = 100_000


@runtime_checkable
class StreamSession(Protocol):
    """Stateful incremental streaming session for one assistant turn."""

    def feed(self, chunk: bytes) -> None:
        """Consume the next raw UTF-8/byte delta chunk."""
        ...

    def finalize(self) -> ParsedTurnIR:
        """Flush EOF state and return the canonical parsed turn."""
        ...


@runtime_checkable
class StreamingParserAdapter(Protocol):
    """Adapter interface for any streaming + batch LLM tool-call parser."""

    name: str
    protocol: ProtocolFamily

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        """Parse the complete assistant turn payload in batch mode."""
        ...

    def new_stream(self) -> StreamSession:
        """Create a fresh stateful streaming session."""
        ...


def _estimate_ir_bytes(ir: ParsedTurnIR) -> int:
    total = len(ir.reasoning.encode("utf-8", errors="ignore")) + len(
        ir.content.encode("utf-8", errors="ignore")
    )
    for tc in ir.tool_calls:
        total += len(tc.name.encode("utf-8", errors="ignore")) + len(
            tc.arguments_json.encode("utf-8", errors="ignore")
        )
    return total


def run_stream_guarded(
    adapter: StreamingParserAdapter,
    chunks: list[bytes],
    *,
    config: ResourceGuardConfig | None = None,
) -> ParsedTurnIR:
    """Execute a streaming session under strict wall-time, chunk, and output-byte guards."""
    cfg = config or ResourceGuardConfig()
    if len(chunks) > cfg.max_chunks:
        raise ResourceLimitExceededError(
            f"Chunk count {len(chunks)} exceeds guard limit {cfg.max_chunks}.",
            FailureKind.NON_PROGRESS_LOOP,
        )
    t0 = time.perf_counter()
    session = adapter.new_stream()
    for idx, chunk in enumerate(chunks):
        session.feed(chunk)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > cfg.max_wall_ms:
            raise ResourceLimitExceededError(
                f"Streaming parser exceeded {cfg.max_wall_ms:.1f}ms wall budget at chunk {idx}.",
                FailureKind.NON_PROGRESS_LOOP,
            )
    result = session.finalize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if elapsed_ms > cfg.max_wall_ms:
        raise ResourceLimitExceededError(
            f"Streaming parser exceeded {cfg.max_wall_ms:.1f}ms wall budget in finalize().",
            FailureKind.NON_PROGRESS_LOOP,
        )
    out_bytes = _estimate_ir_bytes(result)
    if out_bytes > cfg.max_output_bytes:
        raise ResourceLimitExceededError(
            f"Streaming parser output ({out_bytes} bytes) exceeded {cfg.max_output_bytes} byte cap.",
            FailureKind.NON_PROGRESS_LOOP,
        )
    return result


def load_adapter(spec: str) -> StreamingParserAdapter:
    """Load an adapter by built-in specifier or Python ``module.path:factory`` target.

    Built-in shorthands:
      - ``reference:<protocol>`` (e.g., ``reference:hermes``, ``reference:qwen3_xml``)
      - ``mutant:<name>`` (e.g., ``mutant:coalesced_think_tool_drop``)
      - ``my_pkg.parsers:make_adapter`` (callable returning ``StreamingParserAdapter`` or instance)
    """
    from turnfuzz.parsers.mutants import get_mutant_adapter
    from turnfuzz.parsers.reference import ReferenceParserAdapter

    if spec.startswith("reference:"):
        proto_str = spec.split(":", 1)[1].strip()
        return ReferenceParserAdapter(ProtocolFamily(proto_str))
    if spec.startswith("mutant:"):
        mutant_name = spec.split(":", 1)[1].strip()
        return get_mutant_adapter(mutant_name)
    if ":" not in spec:
        raise ValueError(
            f"Invalid adapter spec {spec!r}. Expected 'reference:<protocol>', "
            "'mutant:<name>', or 'module.path:factory'."
        )
    mod_name, attr_name = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    target = getattr(module, attr_name)
    obj = target() if callable(target) else target
    if not isinstance(obj, StreamingParserAdapter):
        raise TypeError(
            f"Adapter loaded from {spec!r} does not satisfy StreamingParserAdapter protocol."
        )
    return obj
