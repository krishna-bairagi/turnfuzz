"""Spec-faithful O(N) incremental byte-pushdown reference parsers and encoders for 5 open-model tool protocols.

Supported protocol families:
  - ``hermes``:      ``<think>...</think>`` + ``<tool_call>{"name":...,"arguments":...}</tool_call>``
  - ``qwen3_xml``:   ``<think>...</think>`` + ``<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>``
  - ``llama3_json``: ``<think>...</think>`` + ``<|python_tag|>{"name":...,"parameters":...}<|eom_id|>``
  - ``deepseek``:    ``<think>...</think>`` + DeepSeek fullwidth tool_calls_begin/tool_call_begin/tool_sep/json/end blocks
  - ``mistral``:     ``<think>...</think>`` + ``[TOOL_CALLS][{"name":...,"arguments":...}]``

Performance & correctness invariants:
  1. Incremental UTF-8 decoding (``codecs.getincrementaldecoder("utf-8")``) so mid-codepoint
     chunk splits NEVER corrupt multi-byte UTF-8 characters.
  2. Incremental O(N) JSON brace/string-literal scanner so even 1-byte-per-chunk streaming of
     multi-kilobyte arguments runs in strictly linear time (zero O(N^2) rescanning).
  3. Immediate close-tag adjacency check so a missing closing tag never swallows subsequent tool calls.
  4. Exact lossless JSON AST re-serialization preserving duplicate keys and strict types.
"""

from __future__ import annotations

import codecs
import json

from turnfuzz.ir.json_ast import (
    JArray,
    JObject,
    JsonParseError,
    JsonValue,
    JString,
    parse_json_lossless,
    serialize_json_lossless,
)
from turnfuzz.ir.models import ParsedTurnIR, ProtocolFamily, ToolCallIR

DEEPSEEK_CALLS_BEGIN = "<\uff5ctool\u2581calls\u2581begin\uff5c>"
DEEPSEEK_CALLS_END = "<\uff5ctool\u2581calls\u2581end\uff5c>"
DEEPSEEK_CALL_BEGIN = "<\uff5ctool\u2581call\u2581begin\uff5c>"
DEEPSEEK_CALL_END = "<\uff5ctool\u2581call\u2581end\uff5c>"
DEEPSEEK_SEP = "<\uff5ctool\u2581sep\uff5c>"


class _IncrementalJsonScanner:
    """O(N) incremental scanner for a single balanced JSON object/array across arbitrary chunks."""

    def __init__(self, start: int) -> None:
        self.start = start
        self.pos = start
        self.started = False
        self.done = False
        self.failed = False
        self.end_pos: int | None = None
        self._stack: list[str] = []
        self._in_string = False
        self._escaped = False

    def advance(self, buf: str) -> int | None:
        """Advance cursor through ``buf`` from ``self.pos``; return end index once balanced, else None."""
        if self.done:
            return self.end_pos
        if self.failed:
            return None
        n = len(buf)
        i = self.pos
        if not self.started:
            while i < n and buf[i] in " \t\r\n":
                i += 1
            if i >= n:
                self.pos = i
                return None
            if buf[i] not in "{[":
                self.failed = True
                self.pos = i
                return None
            self.started = True

        while i < n:
            ch = buf[i]
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                elif ch == "\\":
                    self._escaped = True
                elif ch == '"':
                    self._in_string = False
            else:
                if ch == '"':
                    self._in_string = True
                elif ch == "{":
                    self._stack.append("}")
                elif ch == "[":
                    self._stack.append("]")
                elif ch in "}]":
                    if not self._stack or self._stack[-1] != ch:
                        self.failed = True
                        self.pos = i + 1
                        return None
                    self._stack.pop()
                    if not self._stack:
                        self.done = True
                        self.end_pos = i + 1
                        self.pos = i + 1
                        return self.end_pos
            i += 1
        self.pos = i
        return None


def _scan_balanced_json(text: str, start: int) -> int | None:
    """Return index immediately after balanced JSON object/array starting at ``start``, or None."""
    scanner = _IncrementalJsonScanner(start)
    return scanner.advance(text)


def _match_immediate_close_tag(text: str, json_end: int, close_tag: str) -> int | None:
    """If ``close_tag`` appears immediately after optional whitespace at ``json_end``, return end index."""
    n = len(text)
    i = json_end
    while i < n and text[i] in " \t\r\n":
        i += 1
    if text.startswith(close_tag, i):
        return i + len(close_tag)
    return None


def _could_be_partial_close_tag(text: str, json_end: int, close_tag: str) -> bool:
    """Return True if the remaining suffix after ``json_end`` could still become ``close_tag``."""
    n = len(text)
    i = json_end
    while i < n and text[i] in " \t\r\n":
        i += 1
    rem = text[i:]
    if not rem:
        return True
    return len(rem) < len(close_tag) and close_tag.startswith(rem)


def _extract_tool_call_from_json_obj(
    raw_json: str, *, args_key: str, ordinal: int
) -> ToolCallIR | None:
    """Parse a JSON tool-call object using the lossless AST, preserving duplicate keys & types."""
    try:
        ast = parse_json_lossless(raw_json)
    except JsonParseError:
        return None
    if not isinstance(ast, JObject):
        return None
    name_node = ast.get("name")
    if not isinstance(name_node, JString):
        return None
    args_node = ast.get(args_key)
    if args_node is None and args_key == "parameters":
        args_node = ast.get("arguments")
    if args_node is None:
        args_json = "{}"
    elif isinstance(args_node, JString):
        try:
            inner = parse_json_lossless(args_node.value)
            args_json = serialize_json_lossless(inner)
        except JsonParseError:
            args_json = serialize_json_lossless(args_node)
    else:
        args_json = serialize_json_lossless(args_node)
    return ToolCallIR(
        ordinal=ordinal, name=name_node.value, arguments_json=args_json, completed=True
    )


def _format_qwen3_param_value(val: JsonValue) -> str:
    """Encode one parameter value in Qwen3 XML format without losing string-vs-number distinction."""
    if isinstance(val, JString):
        s = val.value
        stripped = s.strip()
        if stripped in ("true", "false", "null", "") or s != stripped:
            return json.dumps(s, ensure_ascii=False)
        if stripped[0] in '{["-' or ("0" <= stripped[0] <= "9"):
            return json.dumps(s, ensure_ascii=False)
        return s
    return serialize_json_lossless(val)


def _parse_qwen3_param_value(raw: str) -> JsonValue:
    """Parse one Qwen3 XML parameter body strictly preserving typed literals vs strings."""
    text = raw
    if text.startswith("\n"):
        text = text[1:]
    if text.endswith("\n"):
        text = text[:-1]
    try:
        return parse_json_lossless(text)
    except JsonParseError:
        return JString(text)


def is_format_ambiguous(turn: ParsedTurnIR, protocol: ProtocolFamily) -> str | None:
    """Return a reason string if ``turn`` cannot be unambiguously encoded in ``protocol``, else None."""
    if "</think>" in turn.reasoning:
        return "Reasoning contains literal '</think>' delimiter which cannot be escaped in <think> blocks."
    content_markers: dict[ProtocolFamily, tuple[str, ...]] = {
        ProtocolFamily.HERMES: ("<think>", "<tool_call>"),
        ProtocolFamily.QWEN3_XML: ("<think>", "<tool_call>"),
        ProtocolFamily.LLAMA3_JSON: ("<think>", "<|python_tag|>"),
        ProtocolFamily.DEEPSEEK: ("<think>", DEEPSEEK_CALLS_BEGIN),
        ProtocolFamily.MISTRAL: ("<think>", "[TOOL_CALLS]"),
    }
    for marker in content_markers[protocol]:
        if marker in turn.content:
            return f"Assistant content contains unescaped protocol marker {marker!r}."

    if protocol == ProtocolFamily.QWEN3_XML:
        for tc in turn.tool_calls:
            if tc.name != tc.name.strip() or ">" in tc.name or "</function>" in tc.name:
                return f"Qwen3 XML cannot represent tool name unambiguously: {tc.name!r}"
            try:
                ast = parse_json_lossless(tc.arguments_json)
            except JsonParseError:
                return "Invalid JSON arguments cannot be encoded in Qwen3 XML."
            if not isinstance(ast, JObject):
                return "Qwen3 XML requires object-shaped tool arguments."
            for k, v in ast.pairs:
                if k != k.strip() or ">" in k or "</parameter>" in k:
                    return f"Qwen3 XML parameter name cannot be represented unambiguously: {k!r}"
                encoded = _format_qwen3_param_value(v)
                if (
                    "</parameter>" in encoded
                    or "</function>" in encoded
                    or "</tool_call>" in encoded
                ):
                    return (
                        f"Qwen3 XML cannot unambiguously represent literal XML closing tag inside "
                        f"parameter {k!r} without CDATA/entity escaping."
                    )
    elif protocol == ProtocolFamily.DEEPSEEK:
        for tc in turn.tool_calls:
            if (
                tc.name != tc.name.strip()
                or "\n" in tc.name
                or "```json" in tc.name
                or DEEPSEEK_SEP in tc.name
                or DEEPSEEK_CALL_END in tc.name
            ):
                return (
                    f"DeepSeek wire format cannot represent tool name unambiguously: {tc.name!r}."
                )
            try:
                ast = parse_json_lossless(tc.arguments_json)
            except JsonParseError:
                return "Invalid JSON arguments cannot be encoded in DeepSeek format."
            if not isinstance(ast, (JObject, JArray)):
                return "DeepSeek wire format requires JSON object or array tool arguments."
    return None


def encode_turn(turn: ParsedTurnIR, protocol: ProtocolFamily) -> bytes:
    """Encode a canonical ``ParsedTurnIR`` into exact UTF-8 wire bytes for ``protocol``."""
    parts: list[str] = []
    if turn.reasoning:
        parts.append(f"<think>{turn.reasoning}</think>")
    if turn.content:
        parts.append(turn.content)

    if protocol == ProtocolFamily.HERMES:
        for tc in turn.tool_calls:
            payload = f'{{"name":{json.dumps(tc.name, ensure_ascii=False)},"arguments":{tc.arguments_json}}}'
            parts.append(f"<tool_call>\n{payload}\n</tool_call>")
    elif protocol == ProtocolFamily.QWEN3_XML:
        for tc in turn.tool_calls:
            ast = parse_json_lossless(tc.arguments_json)
            if not isinstance(ast, JObject):
                raise ValueError("Qwen3 XML encoding requires a JSON object for arguments.")
            param_blocks: list[str] = []
            for k, v in ast.pairs:
                encoded_val = _format_qwen3_param_value(v)
                param_blocks.append(f"<parameter={k}>\n{encoded_val}\n</parameter>")
            inner = "\n".join(param_blocks)
            if inner:
                parts.append(
                    f"<tool_call>\n<function={tc.name}>\n{inner}\n</function>\n</tool_call>"
                )
            else:
                parts.append(f"<tool_call>\n<function={tc.name}>\n</function>\n</tool_call>")
    elif protocol == ProtocolFamily.LLAMA3_JSON:
        for tc in turn.tool_calls:
            payload = f'{{"name":{json.dumps(tc.name, ensure_ascii=False)},"parameters":{tc.arguments_json}}}'
            parts.append(f"<|python_tag|>{payload}<|eom_id|>")
    elif protocol == ProtocolFamily.DEEPSEEK:
        if turn.tool_calls:
            blocks: list[str] = []
            for tc in turn.tool_calls:
                blocks.append(
                    f"{DEEPSEEK_CALL_BEGIN}function{DEEPSEEK_SEP}{tc.name}\n"
                    f"```json\n{tc.arguments_json}\n```{DEEPSEEK_CALL_END}"
                )
            parts.append(f"{DEEPSEEK_CALLS_BEGIN}{''.join(blocks)}{DEEPSEEK_CALLS_END}")
    elif protocol == ProtocolFamily.MISTRAL:
        if turn.tool_calls:
            objs = [
                f'{{"name":{json.dumps(tc.name, ensure_ascii=False)},"arguments":{tc.arguments_json}}}'
                for tc in turn.tool_calls
            ]
            parts.append(f"[TOOL_CALLS][{','.join(objs)}]")
    else:
        raise ValueError(f"Unsupported protocol: {protocol}")

    return "".join(parts).encode("utf-8")


def _parse_complete_text(text: str, protocol: ProtocolFamily) -> ParsedTurnIR:
    """Spec-faithful parser over fully-decoded turn text for any of the 5 protocols."""
    pos = 0
    n = len(text)
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[ToolCallIR] = []

    if protocol == ProtocolFamily.HERMES:
        while pos < n:
            idx_think = text.find("<think>", pos)
            idx_tool = text.find("<tool_call>", pos)
            candidates = [i for i in (idx_think, idx_tool) if i != -1]
            if not candidates:
                content_parts.append(text[pos:])
                break
            nxt = min(candidates)
            if nxt > pos:
                content_parts.append(text[pos:nxt])
            if nxt == idx_think:
                body_start = nxt + len("<think>")
                end_think = text.find("</think>", body_start)
                if end_think == -1:
                    reasoning_parts.append(text[body_start:])
                    break
                reasoning_parts.append(text[body_start:end_think])
                pos = end_think + len("</think>")
            else:
                body_start = nxt + len("<tool_call>")
                json_end = _scan_balanced_json(text, body_start)
                if json_end is None:
                    end_tag = text.find("</tool_call>", body_start)
                    if end_tag == -1:
                        break
                    pos = end_tag + len("</tool_call>")
                    continue
                raw_json = text[body_start:json_end].strip()
                tc = _extract_tool_call_from_json_obj(
                    raw_json, args_key="arguments", ordinal=len(tool_calls)
                )
                if tc is not None:
                    tool_calls.append(tc)
                close_after = _match_immediate_close_tag(text, json_end, "</tool_call>")
                pos = close_after if close_after is not None else json_end

    elif protocol == ProtocolFamily.QWEN3_XML:
        while pos < n:
            idx_think = text.find("<think>", pos)
            idx_tool = text.find("<tool_call>", pos)
            candidates = [i for i in (idx_think, idx_tool) if i != -1]
            if not candidates:
                content_parts.append(text[pos:])
                break
            nxt = min(candidates)
            if nxt > pos:
                content_parts.append(text[pos:nxt])
            if nxt == idx_think:
                body_start = nxt + len("<think>")
                end_think = text.find("</think>", body_start)
                if end_think == -1:
                    reasoning_parts.append(text[body_start:])
                    break
                reasoning_parts.append(text[body_start:end_think])
                pos = end_think + len("</think>")
            else:
                body_start = nxt + len("<tool_call>")
                end_tool = text.find("</tool_call>", body_start)
                if end_tool == -1:
                    break
                block = text[body_start:end_tool]
                fn_idx = block.find("<function=")
                if fn_idx != -1:
                    fn_gt = block.find(">", fn_idx)
                    fn_end = block.find("</function>", fn_gt + 1) if fn_gt != -1 else -1
                    if fn_gt != -1 and fn_end != -1:
                        fn_name = block[fn_idx + len("<function=") : fn_gt].strip()
                        fn_body = block[fn_gt + 1 : fn_end]
                        pairs: list[tuple[str, JsonValue]] = []
                        p_pos = 0
                        while True:
                            p_idx = fn_body.find("<parameter=", p_pos)
                            if p_idx == -1:
                                break
                            p_gt = fn_body.find(">", p_idx)
                            if p_gt == -1:
                                break
                            p_name = fn_body[p_idx + len("<parameter=") : p_gt].strip()
                            p_end = fn_body.find("</parameter>", p_gt + 1)
                            if p_end == -1:
                                break
                            raw_val = fn_body[p_gt + 1 : p_end]
                            pairs.append((p_name, _parse_qwen3_param_value(raw_val)))
                            p_pos = p_end + len("</parameter>")
                        args_ast = JObject(tuple(pairs))
                        tool_calls.append(
                            ToolCallIR(
                                ordinal=len(tool_calls),
                                name=fn_name,
                                arguments_json=serialize_json_lossless(args_ast),
                                completed=True,
                            )
                        )
                pos = end_tool + len("</tool_call>")

    elif protocol == ProtocolFamily.LLAMA3_JSON:
        while pos < n:
            idx_think = text.find("<think>", pos)
            idx_tag = text.find("<|python_tag|>", pos)
            candidates = [i for i in (idx_think, idx_tag) if i != -1]
            if not candidates:
                content_parts.append(text[pos:])
                break
            nxt = min(candidates)
            if nxt > pos:
                content_parts.append(text[pos:nxt])
            if nxt == idx_think:
                body_start = nxt + len("<think>")
                end_think = text.find("</think>", body_start)
                if end_think == -1:
                    reasoning_parts.append(text[body_start:])
                    break
                reasoning_parts.append(text[body_start:end_think])
                pos = end_think + len("</think>")
            else:
                body_start = nxt + len("<|python_tag|>")
                json_end = _scan_balanced_json(text, body_start)
                if json_end is None:
                    end_eom = text.find("<|eom_id|>", body_start)
                    if end_eom == -1:
                        break
                    pos = end_eom + len("<|eom_id|>")
                    continue
                raw_json = text[body_start:json_end].strip()
                tc = _extract_tool_call_from_json_obj(
                    raw_json, args_key="parameters", ordinal=len(tool_calls)
                )
                if tc is not None:
                    tool_calls.append(tc)
                close_after = _match_immediate_close_tag(text, json_end, "<|eom_id|>")
                pos = close_after if close_after is not None else json_end

    elif protocol == ProtocolFamily.DEEPSEEK:
        while pos < n:
            idx_think = text.find("<think>", pos)
            idx_calls = text.find(DEEPSEEK_CALLS_BEGIN, pos)
            candidates = [i for i in (idx_think, idx_calls) if i != -1]
            if not candidates:
                content_parts.append(text[pos:])
                break
            nxt = min(candidates)
            if nxt > pos:
                content_parts.append(text[pos:nxt])
            if nxt == idx_think:
                body_start = nxt + len("<think>")
                end_think = text.find("</think>", body_start)
                if end_think == -1:
                    reasoning_parts.append(text[body_start:])
                    break
                reasoning_parts.append(text[body_start:end_think])
                pos = end_think + len("</think>")
            else:
                cpos = nxt + len(DEEPSEEK_CALLS_BEGIN)
                while cpos < n:
                    idx_call = text.find(DEEPSEEK_CALL_BEGIN, cpos)
                    idx_end_all = text.find(DEEPSEEK_CALLS_END, cpos)
                    if idx_call == -1 or (idx_end_all != -1 and idx_end_all < idx_call):
                        pos = idx_end_all + len(DEEPSEEK_CALLS_END) if idx_end_all != -1 else n
                        break
                    sep_idx = text.find(DEEPSEEK_SEP, idx_call + len(DEEPSEEK_CALL_BEGIN))
                    if sep_idx == -1:
                        pos = n
                        break
                    name_start = sep_idx + len(DEEPSEEK_SEP)
                    nl_idx = text.find("\n", name_start)
                    if nl_idx == -1:
                        pos = n
                        break
                    fn_name = text[name_start:nl_idx].strip()
                    fence_start = text.find("```json", nl_idx)
                    if fence_start == -1:
                        pos = n
                        break
                    json_search = fence_start + len("```json")
                    json_end = _scan_balanced_json(text, json_search)
                    if json_end is None:
                        call_end = text.find(DEEPSEEK_CALL_END, json_search)
                        cpos = call_end + len(DEEPSEEK_CALL_END) if call_end != -1 else n
                        continue
                    raw_args = text[json_search:json_end].strip()
                    try:
                        parsed_args = parse_json_lossless(raw_args)
                        args_json = serialize_json_lossless(parsed_args)
                    except JsonParseError:
                        args_json = raw_args
                    tool_calls.append(
                        ToolCallIR(
                            ordinal=len(tool_calls),
                            name=fn_name,
                            arguments_json=args_json,
                            completed=True,
                        )
                    )
                    call_end = text.find(DEEPSEEK_CALL_END, json_end)
                    cpos = call_end + len(DEEPSEEK_CALL_END) if call_end != -1 else json_end
                else:
                    pos = n

    elif protocol == ProtocolFamily.MISTRAL:
        while pos < n:
            idx_think = text.find("<think>", pos)
            idx_tc = text.find("[TOOL_CALLS]", pos)
            candidates = [i for i in (idx_think, idx_tc) if i != -1]
            if not candidates:
                content_parts.append(text[pos:])
                break
            nxt = min(candidates)
            if nxt > pos:
                content_parts.append(text[pos:nxt])
            if nxt == idx_think:
                body_start = nxt + len("<think>")
                end_think = text.find("</think>", body_start)
                if end_think == -1:
                    reasoning_parts.append(text[body_start:])
                    break
                reasoning_parts.append(text[body_start:end_think])
                pos = end_think + len("</think>")
            else:
                body_start = nxt + len("[TOOL_CALLS]")
                json_end = _scan_balanced_json(text, body_start)
                if json_end is None:
                    break
                raw_json = text[body_start:json_end].strip()
                try:
                    arr = parse_json_lossless(raw_json)
                except JsonParseError:
                    pos = json_end
                    continue
                if isinstance(arr, JArray):
                    for item in arr.items:
                        if isinstance(item, JObject):
                            tc = _extract_tool_call_from_json_obj(
                                serialize_json_lossless(item),
                                args_key="arguments",
                                ordinal=len(tool_calls),
                            )
                            if tc is not None:
                                tool_calls.append(tc)
                elif isinstance(arr, JObject):
                    tc = _extract_tool_call_from_json_obj(
                        raw_json, args_key="arguments", ordinal=len(tool_calls)
                    )
                    if tc is not None:
                        tool_calls.append(tc)
                pos = json_end

    return ParsedTurnIR(
        reasoning="".join(reasoning_parts),
        content="".join(content_parts),
        tool_calls=tool_calls,
    )


class _ReferenceStreamSession:
    """O(N) incremental byte-pushdown streaming session for ``ReferenceParserAdapter``."""

    def __init__(self, protocol: ProtocolFamily) -> None:
        self._protocol = protocol
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._buf = ""
        self._state = "TEXT"  # TEXT | THINK | TOOL
        self._reasoning: list[str] = []
        self._content: list[str] = []
        self._tool_calls: list[ToolCallIR] = []
        # Incremental O(N) JSON scanner state for the active TOOL block
        self._json_scanner: _IncrementalJsonScanner | None = None
        # DeepSeek incremental cursor inside active DEEPSEEK_CALLS_BEGIN block
        self._ds_cpos: int = 0
        self._ds_scanner: _IncrementalJsonScanner | None = None

    def _reset_tool_scanners(self) -> None:
        self._json_scanner = None
        self._ds_cpos = 0
        self._ds_scanner = None

    def _open_markers(self) -> tuple[str, str]:
        if self._protocol == ProtocolFamily.HERMES:
            return ("<think>", "<tool_call>")
        if self._protocol == ProtocolFamily.QWEN3_XML:
            return ("<think>", "<tool_call>")
        if self._protocol == ProtocolFamily.LLAMA3_JSON:
            return ("<think>", "<|python_tag|>")
        if self._protocol == ProtocolFamily.DEEPSEEK:
            return ("<think>", DEEPSEEK_CALLS_BEGIN)
        return ("<think>", "[TOOL_CALLS]")

    @staticmethod
    def _safe_prefix_len(buf: str, markers: tuple[str, ...]) -> int:
        max_hold = 0
        for m in markers:
            limit = min(len(buf), len(m) - 1)
            for k in range(limit, 0, -1):
                if buf.endswith(m[:k]):
                    if k > max_hold:
                        max_hold = k
                    break
        return len(buf) - max_hold

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._buf += self._decoder.decode(chunk, final=False)
        self._drain(final=False)

    def finalize(self) -> ParsedTurnIR:
        self._buf += self._decoder.decode(b"", final=True)
        self._drain(final=True)
        return ParsedTurnIR(
            reasoning="".join(self._reasoning),
            content="".join(self._content),
            tool_calls=list(self._tool_calls),
        )

    def _drain(self, *, final: bool) -> None:
        think_open, tool_open = self._open_markers()
        while self._buf:
            if self._state == "TEXT":
                idx_think = self._buf.find(think_open)
                idx_tool = self._buf.find(tool_open)
                found = [i for i in (idx_think, idx_tool) if i != -1]
                if not found:
                    if final:
                        self._content.append(self._buf)
                        self._buf = ""
                    else:
                        safe = self._safe_prefix_len(self._buf, (think_open, tool_open))
                        if safe > 0:
                            self._content.append(self._buf[:safe])
                            self._buf = self._buf[safe:]
                    return
                nxt = min(found)
                if nxt > 0:
                    self._content.append(self._buf[:nxt])
                if nxt == idx_think:
                    self._buf = self._buf[nxt + len(think_open) :]
                    self._state = "THINK"
                else:
                    self._buf = self._buf[nxt:]
                    self._state = "TOOL"
                    self._reset_tool_scanners()

            elif self._state == "THINK":
                end_idx = self._buf.find("</think>")
                if end_idx == -1:
                    if final:
                        self._reasoning.append(self._buf)
                        self._buf = ""
                    else:
                        safe = self._safe_prefix_len(self._buf, ("</think>",))
                        if safe > 0:
                            self._reasoning.append(self._buf[:safe])
                            self._buf = self._buf[safe:]
                    return
                self._reasoning.append(self._buf[:end_idx])
                self._buf = self._buf[end_idx + len("</think>") :]
                self._state = "TEXT"

            elif self._state == "TOOL":
                consumed = self._try_consume_tool_block(final=final)
                if not consumed:
                    return

    def _salvage_deepseek_final(self) -> None:
        parsed = _parse_complete_text(self._buf, ProtocolFamily.DEEPSEEK)
        for tc in parsed.tool_calls:
            self._tool_calls.append(tc.model_copy(update={"ordinal": len(self._tool_calls)}))
        self._buf = ""
        self._state = "TEXT"
        self._reset_tool_scanners()

    def _try_consume_tool_block(self, *, final: bool) -> bool:
        buf = self._buf
        proto = self._protocol

        if proto in (ProtocolFamily.HERMES, ProtocolFamily.LLAMA3_JSON):
            open_tag = "<tool_call>" if proto == ProtocolFamily.HERMES else "<|python_tag|>"
            close_tag = "</tool_call>" if proto == ProtocolFamily.HERMES else "<|eom_id|>"
            args_key = "arguments" if proto == ProtocolFamily.HERMES else "parameters"
            body_start = len(open_tag)
            if self._json_scanner is None:
                self._json_scanner = _IncrementalJsonScanner(body_start)
            json_end = self._json_scanner.advance(buf)
            if json_end is None:
                if self._json_scanner.failed or final:
                    end_tag = buf.find(close_tag, body_start)
                    self._buf = buf[end_tag + len(close_tag) :] if end_tag != -1 else ""
                    self._state = "TEXT"
                    self._reset_tool_scanners()
                    return True
                return False

            close_after = _match_immediate_close_tag(buf, json_end, close_tag)
            if close_after is None:
                if (not final) and _could_be_partial_close_tag(buf, json_end, close_tag):
                    return False
                raw_json = buf[body_start:json_end].strip()
                tc = _extract_tool_call_from_json_obj(
                    raw_json, args_key=args_key, ordinal=len(self._tool_calls)
                )
                if tc is not None:
                    self._tool_calls.append(tc)
                self._buf = buf[json_end:]
                self._state = "TEXT"
                self._reset_tool_scanners()
                return True

            raw_json = buf[body_start:json_end].strip()
            tc = _extract_tool_call_from_json_obj(
                raw_json, args_key=args_key, ordinal=len(self._tool_calls)
            )
            if tc is not None:
                self._tool_calls.append(tc)
            self._buf = buf[close_after:]
            self._state = "TEXT"
            self._reset_tool_scanners()
            return True

        if proto == ProtocolFamily.QWEN3_XML:
            end_tag = buf.find("</tool_call>", len("<tool_call>"))
            if end_tag == -1:
                if final:
                    self._buf = ""
                    self._state = "TEXT"
                    self._reset_tool_scanners()
                    return True
                return False
            block_full = buf[: end_tag + len("</tool_call>")]
            parsed = _parse_complete_text(block_full, ProtocolFamily.QWEN3_XML)
            for tc in parsed.tool_calls:
                self._tool_calls.append(tc.model_copy(update={"ordinal": len(self._tool_calls)}))
            self._buf = buf[end_tag + len("</tool_call>") :]
            self._state = "TEXT"
            self._reset_tool_scanners()
            return True

        if proto == ProtocolFamily.DEEPSEEK:
            if self._ds_cpos == 0:
                self._ds_cpos = len(DEEPSEEK_CALLS_BEGIN)
            while True:
                if self._ds_scanner is not None:
                    json_end = self._ds_scanner.advance(buf)
                    if json_end is None:
                        if self._ds_scanner.failed:
                            call_end = buf.find(DEEPSEEK_CALL_END, self._ds_scanner.start)
                            if call_end == -1:
                                if final:
                                    self._salvage_deepseek_final()
                                    return True
                                return False
                            self._ds_cpos = call_end + len(DEEPSEEK_CALL_END)
                            self._ds_scanner = None
                            continue
                        if final:
                            self._salvage_deepseek_final()
                            return True
                        return False
                    call_end = buf.find(DEEPSEEK_CALL_END, json_end)
                    if call_end == -1:
                        if final:
                            self._salvage_deepseek_final()
                            return True
                        return False
                    self._ds_cpos = call_end + len(DEEPSEEK_CALL_END)
                    self._ds_scanner = None

                idx_call = buf.find(DEEPSEEK_CALL_BEGIN, self._ds_cpos)
                idx_end = buf.find(DEEPSEEK_CALLS_END, self._ds_cpos)
                if idx_end != -1 and (idx_call == -1 or idx_end < idx_call):
                    block_full = buf[: idx_end + len(DEEPSEEK_CALLS_END)]
                    parsed = _parse_complete_text(block_full, ProtocolFamily.DEEPSEEK)
                    for tc in parsed.tool_calls:
                        self._tool_calls.append(
                            tc.model_copy(update={"ordinal": len(self._tool_calls)})
                        )
                    self._buf = buf[idx_end + len(DEEPSEEK_CALLS_END) :]
                    self._state = "TEXT"
                    self._reset_tool_scanners()
                    return True
                if idx_call == -1:
                    if final:
                        self._salvage_deepseek_final()
                        return True
                    return False
                fence = buf.find("```json", idx_call)
                if fence == -1:
                    if final:
                        self._salvage_deepseek_final()
                        return True
                    return False
                self._ds_scanner = _IncrementalJsonScanner(fence + len("```json"))

        # MISTRAL
        body_start = len("[TOOL_CALLS]")
        if self._json_scanner is None:
            self._json_scanner = _IncrementalJsonScanner(body_start)
        json_end = self._json_scanner.advance(buf)
        if json_end is None:
            if self._json_scanner.failed or final:
                self._buf = ""
                self._state = "TEXT"
                self._reset_tool_scanners()
                return True
            return False
        parsed = _parse_complete_text(buf[:json_end], ProtocolFamily.MISTRAL)
        for tc in parsed.tool_calls:
            self._tool_calls.append(tc.model_copy(update={"ordinal": len(self._tool_calls)}))
        self._buf = buf[json_end:]
        self._state = "TEXT"
        self._reset_tool_scanners()
        return True


class ReferenceParserAdapter:
    """Clean, spec-faithful reference adapter for any of the 5 tool-calling protocol families."""

    def __init__(self, protocol: ProtocolFamily) -> None:
        self.protocol = protocol
        self.name = f"reference:{protocol.value}"

    def parse_batch(self, data: bytes) -> ParsedTurnIR:
        text = data.decode("utf-8", errors="strict")
        return _parse_complete_text(text, self.protocol)

    def new_stream(self) -> _ReferenceStreamSession:
        return _ReferenceStreamSession(self.protocol)
