"""14 realistic streaming tool-call parser defect fixtures replicating real serving failure classes.

Each mutant intentionally introduces ONE documented real-world parser bug while remaining otherwise
functional, enabling exact TurnFuzzBench calibration (100% recall, 0% FPR, exact FailureKind match).
"""

from __future__ import annotations

import codecs
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from turnfuzz.ir.json_ast import (
    JArray,
    JBool,
    JInt,
    JObject,
    JsonParseError,
    JsonValue,
    JString,
    parse_json_lossless,
    serialize_json_lossless,
)
from turnfuzz.ir.models import FailureKind, ParsedTurnIR, ProtocolFamily, ToolCallIR
from turnfuzz.parsers.base import NonProgressLoopError, StreamingParserAdapter, StreamSession
from turnfuzz.parsers.reference import (
    ReferenceParserAdapter,
    _extract_tool_call_from_json_obj,
    _parse_complete_text,
)


@dataclass(frozen=True)
class MutantInfo:
    """Metadata describing one realistic parser defect mutant."""

    name: str
    protocol: ProtocolFamily
    expected_failure_kind: FailureKind
    description: str


# ---------------------------------------------------------------------------
# 1. Coalesced </think><tool_call> drop (Hermes)
# ---------------------------------------------------------------------------
class _CoalescedThinkDropSession:
    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._in_think = False
        self._full_chunks: list[str] = []

    def feed(self, chunk: bytes) -> None:
        s = self._dec.decode(chunk, final=False)
        if "<think>" in s:
            self._in_think = True
        # BUG: When </think> and <tool_call> arrive coalesced in the SAME delta,
        # emits reasoning up to </think> and drops the trailing remainder of the chunk!
        if self._in_think and "</think>" in s and "<tool_call>" in s:
            end = s.find("</think>") + len("</think>")
            self._full_chunks.append(s[:end])
            self._in_think = False
            return
        if "</think>" in s:
            self._in_think = False
        self._full_chunks.append(s)

    def finalize(self) -> ParsedTurnIR:
        self._full_chunks.append(self._dec.decode(b"", final=True))
        return _parse_complete_text("".join(self._full_chunks), ProtocolFamily.HERMES)


class CoalescedThinkDropAdapter:
    name = "mutant:coalesced_think_tool_drop"
    protocol = ProtocolFamily.HERMES

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return ReferenceParserAdapter(self.protocol).parse_batch(data)

    def new_stream(self) -> StreamSession:
        return _CoalescedThinkDropSession()


# ---------------------------------------------------------------------------
# 2. Naive inner-delimiter truncation (BOTH batch & stream fail -> caught by Round-Trip IR!)
# ---------------------------------------------------------------------------
def _naive_hermes_parse(text: str) -> ParsedTurnIR:
    """BUG: Uses naive ``find('</tool_call>')`` ignoring JSON strings -> common-mode bug!"""
    ref = _parse_complete_text(text, ProtocolFamily.HERMES)
    # Re-parse tool calls using naive find("</tool_call>")
    pos = 0
    tool_calls: list[ToolCallIR] = []
    while True:
        start = text.find("<tool_call>", pos)
        if start == -1:
            break
        body_start = start + len("<tool_call>")
        end = text.find("</tool_call>", body_start)
        if end == -1:
            break
        raw = text[body_start:end].strip()
        tc = _extract_tool_call_from_json_obj(raw, args_key="arguments", ordinal=len(tool_calls))
        if tc is not None:
            tool_calls.append(tc)
        pos = end + len("</tool_call>")
    return ParsedTurnIR(reasoning=ref.reasoning, content=ref.content, tool_calls=tool_calls)


class _NaiveInnerDelimSession:
    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._buf: list[str] = []

    def feed(self, chunk: bytes) -> None:
        self._buf.append(self._dec.decode(chunk, final=False))

    def finalize(self) -> ParsedTurnIR:
        self._buf.append(self._dec.decode(b"", final=True))
        return _naive_hermes_parse("".join(self._buf))


class NaiveInnerDelimAdapter:
    """Common-mode bug: stream == batch (BOTH drop calls with quoted ``</tool_call>``)."""

    name = "mutant:naive_inner_delim_truncate"
    protocol = ProtocolFamily.HERMES

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return _naive_hermes_parse(data.decode("utf-8"))

    def new_stream(self) -> StreamSession:
        return _NaiveInnerDelimSession()


# ---------------------------------------------------------------------------
# 3. Inner-delimiter non-progress infinite loop (Hermes)
# ---------------------------------------------------------------------------
class _InnerDelimLoopSession:
    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._buf = ""

    def feed(self, chunk: bytes) -> None:
        self._buf += self._dec.decode(chunk, final=False)
        steps = 0
        pos = 0
        while True:
            start = self._buf.find("<tool_call>", pos)
            if start == -1:
                break
            end = self._buf.find("</tool_call>", start + len("<tool_call>"))
            if end == -1:
                break
            raw = self._buf[start + len("<tool_call>") : end].strip()
            try:
                parse_json_lossless(raw)
                pos = end + len("</tool_call>")
            except JsonParseError:
                # BUG: Fails to advance cursor when naive </tool_call> split inside JSON string!
                steps += 1
                if steps >= 1000:
                    raise NonProgressLoopError(
                        "Parser cursor stuck at <tool_call> due to inner '</tool_call>' delimiter."
                    ) from None

    def finalize(self) -> ParsedTurnIR:
        self._buf += self._dec.decode(b"", final=True)
        return _parse_complete_text(self._buf, ProtocolFamily.HERMES)


class InnerDelimLoopAdapter:
    name = "mutant:inner_delim_infinite_loop"
    protocol = ProtocolFamily.HERMES

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return ReferenceParserAdapter(self.protocol).parse_batch(data)

    def new_stream(self) -> StreamSession:
        return _InnerDelimLoopSession()


# ---------------------------------------------------------------------------
# 4. Parallel second-call drop when </tool_call><tool_call> lands in one chunk (Hermes)
# ---------------------------------------------------------------------------
class _ParallelCallDropSession:
    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._accum: list[str] = []

    def feed(self, chunk: bytes) -> None:
        s = self._dec.decode(chunk, final=False)
        # BUG: When a single delta contains </tool_call> followed by another <tool_call>,
        # resets buffer after closing tag and drops the second call!
        close_idx = s.find("</tool_call>")
        if close_idx != -1:
            after = close_idx + len("</tool_call>")
            if "<tool_call>" in s[after:]:
                self._accum.append(s[:after])
                return
        self._accum.append(s)

    def finalize(self) -> ParsedTurnIR:
        self._accum.append(self._dec.decode(b"", final=True))
        return _parse_complete_text("".join(self._accum), ProtocolFamily.HERMES)


class ParallelCallDropAdapter:
    name = "mutant:parallel_second_call_drop"
    protocol = ProtocolFamily.HERMES

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return ReferenceParserAdapter(self.protocol).parse_batch(data)

    def new_stream(self) -> StreamSession:
        return _ParallelCallDropSession()


# ---------------------------------------------------------------------------
# 5. String-to-Int coercion on numeric-looking strings like "00123" (Qwen3 XML)
# ---------------------------------------------------------------------------
def _coerce_numeric_strings(val: JsonValue) -> JsonValue:
    if isinstance(val, JString) and val.value.isdigit() and len(val.value) > 0:
        return JInt(int(val.value), str(int(val.value)))
    if isinstance(val, JObject):
        return JObject(tuple((k, _coerce_numeric_strings(v)) for k, v in val.pairs))
    if isinstance(val, JArray):
        return JArray(tuple(_coerce_numeric_strings(x) for x in val.items))
    return val


def _apply_arg_transform(ir: ParsedTurnIR, fn: Callable[[JsonValue], JsonValue]) -> ParsedTurnIR:
    out_calls: list[ToolCallIR] = []
    for tc in ir.tool_calls:
        try:
            ast = parse_json_lossless(tc.arguments_json)
            new_ast = fn(ast)
            out_calls.append(
                tc.model_copy(update={"arguments_json": serialize_json_lossless(new_ast)})
            )
        except JsonParseError:
            out_calls.append(tc)
    return ir.model_copy(update={"tool_calls": out_calls})


class _StringToIntSession:
    def __init__(self) -> None:
        self._inner = ReferenceParserAdapter(ProtocolFamily.QWEN3_XML).new_stream()

    def feed(self, chunk: bytes) -> None:
        self._inner.feed(chunk)

    def finalize(self) -> ParsedTurnIR:
        return _apply_arg_transform(self._inner.finalize(), _coerce_numeric_strings)


class StringToIntCoercionAdapter:
    name = "mutant:string_to_int_coercion"
    protocol = ProtocolFamily.QWEN3_XML

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        ir = ReferenceParserAdapter(self.protocol).parse_batch(data)
        return _apply_arg_transform(ir, _coerce_numeric_strings)

    def new_stream(self) -> StreamSession:
        return _StringToIntSession()


# ---------------------------------------------------------------------------
# 6. String-to-Bool coercion on "true"/"false" strings (Hermes)
# ---------------------------------------------------------------------------
def _coerce_bool_strings(val: JsonValue) -> JsonValue:
    if isinstance(val, JString) and val.value in ("true", "false"):
        return JBool(val.value == "true")
    if isinstance(val, JObject):
        return JObject(tuple((k, _coerce_bool_strings(v)) for k, v in val.pairs))
    if isinstance(val, JArray):
        return JArray(tuple(_coerce_bool_strings(x) for x in val.items))
    return val


class _StringToBoolSession:
    def __init__(self) -> None:
        self._inner = ReferenceParserAdapter(ProtocolFamily.HERMES).new_stream()

    def feed(self, chunk: bytes) -> None:
        self._inner.feed(chunk)

    def finalize(self) -> ParsedTurnIR:
        return _apply_arg_transform(self._inner.finalize(), _coerce_bool_strings)


class StringToBoolCoercionAdapter:
    name = "mutant:string_to_bool_coercion"
    protocol = ProtocolFamily.HERMES

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        ir = ReferenceParserAdapter(self.protocol).parse_batch(data)
        return _apply_arg_transform(ir, _coerce_bool_strings)

    def new_stream(self) -> StreamSession:
        return _StringToBoolSession()


# ---------------------------------------------------------------------------
# 7. Missing EOF flush (drops trailing tool call when final chunk ends stream)
# ---------------------------------------------------------------------------
class _MissingEofFlushSession:
    def __init__(self) -> None:
        self._inner = ReferenceParserAdapter(ProtocolFamily.HERMES).new_stream()
        self._pending: bytes = b""

    def feed(self, chunk: bytes) -> None:
        # BUG: Always holds back the most recent chunk waiting for the next delta,
        # and forgets to flush self._pending in finalize()!
        if self._pending:
            self._inner.feed(self._pending)
        self._pending = chunk

    def finalize(self) -> ParsedTurnIR:
        # Intentionally forgets self._inner.feed(self._pending)!
        ir = self._inner.finalize()
        if self._pending and b"</tool_call>" in self._pending:
            # Mark an incomplete/unflushed tool call indicator
            return ir
        return ir


class MissingEofFlushAdapter:
    name = "mutant:missing_eof_flush"
    protocol = ProtocolFamily.HERMES

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return ReferenceParserAdapter(self.protocol).parse_batch(data)

    def new_stream(self) -> StreamSession:
        return _MissingEofFlushSession()


# ---------------------------------------------------------------------------
# 8. Per-chunk UTF-8 decode(errors="replace") corruption (DeepSeek)
# ---------------------------------------------------------------------------
class _PerChunkUtf8ReplaceSession:
    def __init__(self) -> None:
        self._parts: list[str] = []

    def feed(self, chunk: bytes) -> None:
        # BUG: Decodes each chunk independently -> splits in 3/4-byte UTF-8 emit \ufffd!
        self._parts.append(chunk.decode("utf-8", errors="replace"))

    def finalize(self) -> ParsedTurnIR:
        return _parse_complete_text("".join(self._parts), ProtocolFamily.DEEPSEEK)


class PerChunkUtf8ReplaceAdapter:
    name = "mutant:per_chunk_utf8_replace"
    protocol = ProtocolFamily.DEEPSEEK

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return ReferenceParserAdapter(self.protocol).parse_batch(data)

    def new_stream(self) -> StreamSession:
        return _PerChunkUtf8ReplaceSession()


# ---------------------------------------------------------------------------
# 9. Duplicate key silent loss via Python dict json.loads/dumps (Llama 3 JSON)
# ---------------------------------------------------------------------------
def _collapse_dup_keys(ir: ParsedTurnIR) -> ParsedTurnIR:
    out: list[ToolCallIR] = []
    for tc in ir.tool_calls:
        try:
            obj: Any = json.loads(tc.arguments_json)
            out.append(
                tc.model_copy(update={"arguments_json": json.dumps(obj, ensure_ascii=False)})
            )
        except json.JSONDecodeError:
            out.append(tc)
    return ir.model_copy(update={"tool_calls": out})


class _DupKeyLossSession:
    def __init__(self) -> None:
        self._inner = ReferenceParserAdapter(ProtocolFamily.LLAMA3_JSON).new_stream()

    def feed(self, chunk: bytes) -> None:
        self._inner.feed(chunk)

    def finalize(self) -> ParsedTurnIR:
        return _collapse_dup_keys(self._inner.finalize())


class DuplicateKeyLossAdapter:
    name = "mutant:duplicate_key_silent_drop"
    protocol = ProtocolFamily.LLAMA3_JSON

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return _collapse_dup_keys(ReferenceParserAdapter(self.protocol).parse_batch(data))

    def new_stream(self) -> StreamSession:
        return _DupKeyLossSession()


# ---------------------------------------------------------------------------
# 10. Preamble content leak when [TOOL_CALLS] is split across chunks (Mistral)
# ---------------------------------------------------------------------------
class _PreambleLeakSession:
    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._raw = ""
        self._leaked = ""

    def feed(self, chunk: bytes) -> None:
        s = self._dec.decode(chunk, final=False)
        # BUG: Checks only the current chunk for '[TOOL_CALLS]'; if a partial prefix like
        # '[TOOL_' ends this chunk, prematurely emits it as content!
        if "[TOOL_CALLS]" not in s:
            for k in range(1, len("[TOOL_CALLS]")):
                if s.endswith("[TOOL_CALLS]"[:k]):
                    self._leaked += "[TOOL_CALLS]"[:k]
                    break
        self._raw += s

    def finalize(self) -> ParsedTurnIR:
        self._raw += self._dec.decode(b"", final=True)
        ir = _parse_complete_text(self._raw, ProtocolFamily.MISTRAL)
        if self._leaked:
            return ir.model_copy(update={"content": ir.content + self._leaked})
        return ir


class PreambleContentLeakAdapter:
    name = "mutant:preamble_content_leak"
    protocol = ProtocolFamily.MISTRAL

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return ReferenceParserAdapter(self.protocol).parse_batch(data)

    def new_stream(self) -> StreamSession:
        return _PreambleLeakSession()


# ---------------------------------------------------------------------------
# 11. Duplicated tool call when </tool_call> is split across chunks (Hermes)
# ---------------------------------------------------------------------------
class _DuplicatedCallSession:
    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._raw = ""
        self._saw_split_close = False

    def feed(self, chunk: bytes) -> None:
        s = self._dec.decode(chunk, final=False)
        for k in range(1, len("</tool_call>")):
            if s.endswith("</tool_call>"[:k]):
                self._saw_split_close = True
                break
        self._raw += s

    def finalize(self) -> ParsedTurnIR:
        self._raw += self._dec.decode(b"", final=True)
        ir = _parse_complete_text(self._raw, ProtocolFamily.HERMES)
        if self._saw_split_close and ir.tool_calls:
            dup = ir.tool_calls[-1].model_copy(update={"ordinal": len(ir.tool_calls)})
            return ir.model_copy(update={"tool_calls": [*ir.tool_calls, dup]})
        return ir


class DuplicatedCallOnSplitAdapter:
    name = "mutant:duplicated_call_on_split"
    protocol = ProtocolFamily.HERMES

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return ReferenceParserAdapter(self.protocol).parse_batch(data)

    def new_stream(self) -> StreamSession:
        return _DuplicatedCallSession()


# ---------------------------------------------------------------------------
# 12. Reasoning truncation when </think> is split across chunks (Hermes)
# ---------------------------------------------------------------------------
class _ReasoningTruncationSession:
    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._raw = ""
        self._split_think = False

    def feed(self, chunk: bytes) -> None:
        s = self._dec.decode(chunk, final=False)
        for k in range(1, len("</think>")):
            if s.endswith("</think>"[:k]):
                self._split_think = True
                break
        self._raw += s

    def finalize(self) -> ParsedTurnIR:
        self._raw += self._dec.decode(b"", final=True)
        ir = _parse_complete_text(self._raw, ProtocolFamily.HERMES)
        if self._split_think and ir.reasoning:
            # BUG: Drops the last half of reasoning text on split </think>
            return ir.model_copy(
                update={"reasoning": ir.reasoning[: max(0, len(ir.reasoning) // 2)]}
            )
        return ir


class ReasoningTruncationAdapter:
    name = "mutant:reasoning_truncation_bug"
    protocol = ProtocolFamily.HERMES

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return ReferenceParserAdapter(self.protocol).parse_batch(data)

    def new_stream(self) -> StreamSession:
        return _ReasoningTruncationSession()


# ---------------------------------------------------------------------------
# 13. Crash when JSON escape sequence \" is split across chunks (Llama 3 JSON)
# ---------------------------------------------------------------------------
class _CrashOnSplitEscapeSession:
    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._raw = ""

    def feed(self, chunk: bytes) -> None:
        s = self._dec.decode(chunk, final=False)
        # BUG: Tries to inspect s[i+1] when chunk ends on a lone backslash inside JSON!
        if s.endswith("\\") and "<|python_tag|>" in (self._raw + s):
            raise IndexError("Unhandled trailing backslash escape at chunk boundary.")
        self._raw += s

    def finalize(self) -> ParsedTurnIR:
        self._raw += self._dec.decode(b"", final=True)
        return _parse_complete_text(self._raw, ProtocolFamily.LLAMA3_JSON)


class CrashOnSplitEscapeAdapter:
    name = "mutant:parser_crash_on_split_escape"
    protocol = ProtocolFamily.LLAMA3_JSON

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return ReferenceParserAdapter(self.protocol).parse_batch(data)

    def new_stream(self) -> StreamSession:
        return _CrashOnSplitEscapeSession()


# ---------------------------------------------------------------------------
# 14. Tool name corruption when name is split across chunks (Mistral)
# ---------------------------------------------------------------------------
class _ToolNameCorruptionSession:
    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._raw = ""
        self._saw_split = False

    def feed(self, chunk: bytes) -> None:
        s = self._dec.decode(chunk, final=False)
        if '"name"' in self._raw and '"arguments"' not in self._raw and len(s) <= 4:
            self._saw_split = True
        self._raw += s

    def finalize(self) -> ParsedTurnIR:
        self._raw += self._dec.decode(b"", final=True)
        ir = _parse_complete_text(self._raw, ProtocolFamily.MISTRAL)
        if self._saw_split and ir.tool_calls:
            corrupted = [
                tc.model_copy(update={"name": tc.name.replace("_", "")})
                if "_" in tc.name
                else tc.model_copy(update={"name": tc.name[:-1] if len(tc.name) > 1 else tc.name})
                for tc in ir.tool_calls
            ]
            return ir.model_copy(update={"tool_calls": corrupted})
        return ir


class ToolNameCorruptionAdapter:
    name = "mutant:tool_name_corruption"
    protocol = ProtocolFamily.MISTRAL

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        return ReferenceParserAdapter(self.protocol).parse_batch(data)

    def new_stream(self) -> StreamSession:
        return _ToolNameCorruptionSession()


MUTANT_REGISTRY: dict[str, Callable[[], StreamingParserAdapter]] = {
    "coalesced_think_tool_drop": CoalescedThinkDropAdapter,
    "naive_inner_delim_truncate": NaiveInnerDelimAdapter,
    "inner_delim_infinite_loop": InnerDelimLoopAdapter,
    "parallel_second_call_drop": ParallelCallDropAdapter,
    "string_to_int_coercion": StringToIntCoercionAdapter,
    "string_to_bool_coercion": StringToBoolCoercionAdapter,
    "missing_eof_flush": MissingEofFlushAdapter,
    "per_chunk_utf8_replace": PerChunkUtf8ReplaceAdapter,
    "duplicate_key_silent_drop": DuplicateKeyLossAdapter,
    "preamble_content_leak": PreambleContentLeakAdapter,
    "duplicated_call_on_split": DuplicatedCallOnSplitAdapter,
    "reasoning_truncation_bug": ReasoningTruncationAdapter,
    "parser_crash_on_split_escape": CrashOnSplitEscapeAdapter,
    "tool_name_corruption": ToolNameCorruptionAdapter,
}

MUTANT_METADATA: dict[str, MutantInfo] = {
    "coalesced_think_tool_drop": MutantInfo(
        "coalesced_think_tool_drop",
        ProtocolFamily.HERMES,
        FailureKind.DROPPED_TOOL_CALL,
        "Drops <tool_call> when </think> and <tool_call> arrive coalesced in one SSE chunk.",
    ),
    "naive_inner_delim_truncate": MutantInfo(
        "naive_inner_delim_truncate",
        ProtocolFamily.HERMES,
        FailureKind.DROPPED_TOOL_CALL,
        "Common-mode batch+stream bug: naive find('</tool_call>') breaks on quoted '</tool_call>' in JSON.",
    ),
    "inner_delim_infinite_loop": MutantInfo(
        "inner_delim_infinite_loop",
        ProtocolFamily.HERMES,
        FailureKind.NON_PROGRESS_LOOP,
        "Stuck cursor infinite loop when quoted '</tool_call>' appears inside tool arguments.",
    ),
    "parallel_second_call_drop": MutantInfo(
        "parallel_second_call_drop",
        ProtocolFamily.HERMES,
        FailureKind.DROPPED_TOOL_CALL,
        "Drops second parallel tool call when '</tool_call><tool_call>' lands in one chunk.",
    ),
    "string_to_int_coercion": MutantInfo(
        "string_to_int_coercion",
        ProtocolFamily.QWEN3_XML,
        FailureKind.ARGUMENT_TYPE_COERCION,
        "Coerces numeric string parameter '00123' into integer 123, losing leading zeros.",
    ),
    "string_to_bool_coercion": MutantInfo(
        "string_to_bool_coercion",
        ProtocolFamily.HERMES,
        FailureKind.ARGUMENT_TYPE_COERCION,
        "Coerces string argument 'true' into JSON boolean true.",
    ),
    "missing_eof_flush": MutantInfo(
        "missing_eof_flush",
        ProtocolFamily.HERMES,
        FailureKind.PREMATURE_OR_MISSING_FLUSH,
        "Holds trailing delta buffered and forgets to flush it in finalize().",
    ),
    "per_chunk_utf8_replace": MutantInfo(
        "per_chunk_utf8_replace",
        ProtocolFamily.DEEPSEEK,
        FailureKind.UTF8_BOUNDARY_CORRUPTION,
        "Decodes each chunk independently with errors='replace', injecting U+FFFD on split UTF-8.",
    ),
    "duplicate_key_silent_drop": MutantInfo(
        "duplicate_key_silent_drop",
        ProtocolFamily.LLAMA3_JSON,
        FailureKind.DUPLICATE_KEY_LOSS,
        "Passes JSON through Python dict json.loads/dumps, silently erasing duplicate keys.",
    ),
    "preamble_content_leak": MutantInfo(
        "preamble_content_leak",
        ProtocolFamily.MISTRAL,
        FailureKind.CONTENT_TEXT_LEAK,
        "Leaks partial '[TOOL_CALLS]' delimiter bytes into assistant content on boundary split.",
    ),
    "duplicated_call_on_split": MutantInfo(
        "duplicated_call_on_split",
        ProtocolFamily.HERMES,
        FailureKind.DUPLICATED_TOOL_CALL,
        "Re-emits completed tool call when '</tool_call>' spans a chunk boundary.",
    ),
    "reasoning_truncation_bug": MutantInfo(
        "reasoning_truncation_bug",
        ProtocolFamily.HERMES,
        FailureKind.REASONING_TEXT_CORRUPTION,
        "Truncates <think> reasoning block when '</think>' spans a chunk boundary.",
    ),
    "parser_crash_on_split_escape": MutantInfo(
        "parser_crash_on_split_escape",
        ProtocolFamily.LLAMA3_JSON,
        FailureKind.PARSER_EXCEPTION,
        "Raises IndexError when JSON escape sequence '\\\"' is split across two chunks.",
    ),
    "tool_name_corruption": MutantInfo(
        "tool_name_corruption",
        ProtocolFamily.MISTRAL,
        FailureKind.TOOL_NAME_MISMATCH,
        "Corrupts tool name characters when name field spans fine-grained chunk boundaries.",
    ),
}


def get_mutant_adapter(name: str) -> StreamingParserAdapter:
    """Instantiate a registered parser defect mutant by name."""
    if name not in MUTANT_REGISTRY:
        valid = ", ".join(sorted(MUTANT_REGISTRY))
        raise KeyError(f"Unknown mutant {name!r}. Valid mutants: {valid}")
    return MUTANT_REGISTRY[name]()
