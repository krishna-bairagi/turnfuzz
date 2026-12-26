"""Lossless algebraic JSON AST preserving duplicate keys, exact lexemes, and strict types.

Standard Python ``json.loads`` silently erases critical tool-calling invariants:
  - Duplicate object keys (``{"a": 1, "a": 2}`` silently overwrites ``1``)
  - Integer vs Float equivalence in Python (``1 == 1.0`` and ``True == 1``!)
  - Decimal precision loss on large integers / exact numeric strings (``"00123"`` vs ``123``)

``JsonValue`` preserves every distinction explicitly for exact differential verification.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


class JsonParseError(ValueError):
    """Raised when input is not valid RFC 8259 JSON."""


@dataclass(frozen=True)
class JNull:
    def to_python(self) -> Any:
        return None


@dataclass(frozen=True)
class JBool:
    value: bool

    def to_python(self) -> Any:
        return self.value


@dataclass(frozen=True)
class JInt:
    value: int
    raw_lexeme: str

    def to_python(self) -> Any:
        return self.value


@dataclass(frozen=True)
class JFloat:
    value: Decimal
    raw_lexeme: str

    def to_python(self) -> Any:
        return float(self.value)


@dataclass(frozen=True)
class JString:
    value: str

    def to_python(self) -> Any:
        return self.value


@dataclass(frozen=True)
class JArray:
    items: tuple[JsonValue, ...]

    def to_python(self) -> Any:
        return [it.to_python() for it in self.items]


@dataclass(frozen=True)
class JObject:
    pairs: tuple[tuple[str, JsonValue], ...]

    @property
    def has_duplicate_keys(self) -> bool:
        seen: set[str] = set()
        for k, _ in self.pairs:
            if k in seen:
                return True
            seen.add(k)
        return False

    def get(self, key: str) -> JsonValue | None:
        # Last-wins lookup while retaining full pair list for duplicate-key checks
        found: JsonValue | None = None
        for k, v in self.pairs:
            if k == key:
                found = v
        return found

    def to_python(self) -> Any:
        return {k: v.to_python() for k, v in self.pairs}


JsonValue = JNull | JBool | JInt | JFloat | JString | JArray | JObject


class _LosslessJsonParser:
    """Strict RFC 8259 recursive-descent JSON parser preserving duplicate keys & exact numeric lexemes."""

    MAX_DEPTH = 64

    def __init__(self, text: str) -> None:
        self._s = text
        self._n = len(text)
        self._i = 0

    def parse(self) -> JsonValue:
        self._skip_ws()
        val = self._parse_value(0)
        self._skip_ws()
        if self._i != self._n:
            raise JsonParseError(
                f"Trailing characters at offset {self._i}: {self._s[self._i : self._i + 16]!r}"
            )
        return val

    def _skip_ws(self) -> None:
        while self._i < self._n and self._s[self._i] in " \t\r\n":
            self._i += 1

    def _parse_value(self, depth: int) -> JsonValue:
        if depth > self.MAX_DEPTH:
            raise JsonParseError("JSON nesting exceeds maximum depth.")
        if self._i >= self._n:
            raise JsonParseError("Unexpected end of JSON input.")
        ch = self._s[self._i]
        if ch == "{":
            return self._parse_object(depth + 1)
        if ch == "[":
            return self._parse_array(depth + 1)
        if ch == '"':
            return JString(self._parse_string())
        if ch == "t" and self._s.startswith("true", self._i):
            self._i += 4
            return JBool(True)
        if ch == "f" and self._s.startswith("false", self._i):
            self._i += 5
            return JBool(False)
        if ch == "n" and self._s.startswith("null", self._i):
            self._i += 4
            return JNull()
        if ch == "-" or ("0" <= ch <= "9"):
            return self._parse_number()
        raise JsonParseError(f"Unexpected character {ch!r} at offset {self._i}.")

    def _parse_string(self) -> str:
        start = self._i
        assert self._s[self._i] == '"'
        self._i += 1
        while self._i < self._n:
            ch = self._s[self._i]
            if ch == "\\":
                self._i += 2
                continue
            if ch == '"':
                raw = self._s[start : self._i + 1]
                self._i += 1
                try:
                    decoded: Any = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise JsonParseError(
                        f"Invalid JSON string escape at {start}: {exc.msg}"
                    ) from exc
                if not isinstance(decoded, str):
                    raise JsonParseError("Expected string token.")
                if any(0xD800 <= ord(c) <= 0xDFFF for c in decoded):
                    raise JsonParseError(
                        f"Unpaired UTF-16 surrogate in JSON string at offset {start}."
                    )
                return decoded
            if ord(ch) < 0x20:
                raise JsonParseError(f"Unescaped control char 0x{ord(ch):02x} in JSON string.")
            self._i += 1
        raise JsonParseError("Unterminated JSON string.")

    def _parse_number(self) -> JInt | JFloat:
        start = self._i
        if self._s[self._i] == "-":
            self._i += 1
        if self._i >= self._n:
            raise JsonParseError("Incomplete number.")
        if self._s[self._i] == "0":
            self._i += 1
            if self._i < self._n and "0" <= self._s[self._i] <= "9":
                raise JsonParseError(f"Leading zero in JSON number at offset {start}.")
        elif "1" <= self._s[self._i] <= "9":
            while self._i < self._n and "0" <= self._s[self._i] <= "9":
                self._i += 1
        else:
            raise JsonParseError(f"Invalid JSON number at offset {start}.")

        is_float = False
        if self._i < self._n and self._s[self._i] == ".":
            is_float = True
            self._i += 1
            if self._i >= self._n or not ("0" <= self._s[self._i] <= "9"):
                raise JsonParseError("Expected digit after decimal point.")
            while self._i < self._n and "0" <= self._s[self._i] <= "9":
                self._i += 1

        if self._i < self._n and self._s[self._i] in "eE":
            is_float = True
            self._i += 1
            if self._i < self._n and self._s[self._i] in "+-":
                self._i += 1
            if self._i >= self._n or not ("0" <= self._s[self._i] <= "9"):
                raise JsonParseError("Expected digit in exponent.")
            while self._i < self._n and "0" <= self._s[self._i] <= "9":
                self._i += 1

        lexeme = self._s[start : self._i]
        if is_float:
            try:
                return JFloat(Decimal(lexeme), lexeme)
            except (InvalidOperation, ValueError) as exc:
                raise JsonParseError(f"Invalid decimal {lexeme!r}") from exc
        try:
            return JInt(int(lexeme), lexeme)
        except ValueError as exc:
            raise JsonParseError(
                f"Integer literal exceeds Python digit conversion limit ({len(lexeme)} digits)."
            ) from exc

    def _parse_array(self, depth: int) -> JArray:
        assert self._s[self._i] == "["
        self._i += 1
        self._skip_ws()
        items: list[JsonValue] = []
        if self._i < self._n and self._s[self._i] == "]":
            self._i += 1
            return JArray(())
        while True:
            self._skip_ws()
            items.append(self._parse_value(depth))
            self._skip_ws()
            if self._i >= self._n:
                raise JsonParseError("Unterminated JSON array.")
            ch = self._s[self._i]
            if ch == "]":
                self._i += 1
                return JArray(tuple(items))
            if ch != ",":
                raise JsonParseError(f"Expected ',' or ']' in array at offset {self._i}.")
            self._i += 1

    def _parse_object(self, depth: int) -> JObject:
        assert self._s[self._i] == "{"
        self._i += 1
        self._skip_ws()
        pairs: list[tuple[str, JsonValue]] = []
        if self._i < self._n and self._s[self._i] == "}":
            self._i += 1
            return JObject(())
        while True:
            self._skip_ws()
            if self._i >= self._n or self._s[self._i] != '"':
                raise JsonParseError(f"Expected string key in object at offset {self._i}.")
            key = self._parse_string()
            self._skip_ws()
            if self._i >= self._n or self._s[self._i] != ":":
                raise JsonParseError(f"Expected ':' after key {key!r} at offset {self._i}.")
            self._i += 1
            self._skip_ws()
            val = self._parse_value(depth)
            pairs.append((key, val))
            self._skip_ws()
            if self._i >= self._n:
                raise JsonParseError("Unterminated JSON object.")
            ch = self._s[self._i]
            if ch == "}":
                self._i += 1
                return JObject(tuple(pairs))
            if ch != ",":
                raise JsonParseError(f"Expected ',' or '}}' in object at offset {self._i}.")
            self._i += 1


def parse_json_lossless(text: str) -> JsonValue:
    """Parse RFC 8259 JSON into a lossless ``JsonValue`` AST."""
    return _LosslessJsonParser(text).parse()


def serialize_json_lossless(val: JsonValue) -> str:
    """Deterministically serialize ``JsonValue`` back to exact RFC 8259 JSON."""
    if isinstance(val, JNull):
        return "null"
    if isinstance(val, JBool):
        return "true" if val.value else "false"
    if isinstance(val, (JInt, JFloat)):
        return val.raw_lexeme
    if isinstance(val, JString):
        return json.dumps(val.value, ensure_ascii=False)
    if isinstance(val, JArray):
        return "[" + ",".join(serialize_json_lossless(x) for x in val.items) + "]"
    return (
        "{"
        + ",".join(
            f"{json.dumps(k, ensure_ascii=False)}:{serialize_json_lossless(v)}"
            for k, v in val.pairs
        )
        + "}"
    )


def json_ast_from_python(
    obj: Any,
    *,
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> JsonValue:
    """Convert a Python JSON-compatible value into ``JsonValue`` (preserving bool vs int, guarding cycles)."""
    if _depth > _LosslessJsonParser.MAX_DEPTH:
        raise ValueError(
            f"Python object nesting exceeds maximum depth {_LosslessJsonParser.MAX_DEPTH}."
        )
    if obj is None:
        return JNull()
    if isinstance(obj, bool):
        return JBool(obj)
    if isinstance(obj, int):
        try:
            return JInt(obj, str(obj))
        except ValueError as exc:
            raise ValueError("Integer exceeds Python string digit conversion limit.") from exc
    if isinstance(obj, float):
        s = repr(obj)
        return JFloat(Decimal(s), s)
    if isinstance(obj, Decimal):
        return JFloat(obj, str(obj))
    if isinstance(obj, str):
        return JString(obj)
    seen = _seen if _seen is not None else set()
    obj_id = id(obj)
    if obj_id in seen:
        raise ValueError("Circular reference detected in Python object.")
    if isinstance(obj, (list, tuple)):
        seen.add(obj_id)
        try:
            return JArray(
                tuple(json_ast_from_python(x, _depth=_depth + 1, _seen=seen) for x in obj)
            )
        finally:
            seen.discard(obj_id)
    if isinstance(obj, dict):
        seen.add(obj_id)
        try:
            return JObject(
                tuple(
                    (str(k), json_ast_from_python(v, _depth=_depth + 1, _seen=seen))
                    for k, v in obj.items()
                )
            )
        finally:
            seen.discard(obj_id)
    raise TypeError(f"Unsupported JSON value type: {type(obj).__name__}")


def json_values_equal_strict(
    a: JsonValue,
    b: JsonValue,
    *,
    check_key_order: bool = False,
    check_lexemes: bool = False,
) -> bool:
    """Type-strict equality: ``JInt(1) != JFloat(1.0)``, ``JBool(True) != JInt(1)``, ``JString('00123') != JInt(123)``."""
    if type(a) is not type(b):
        return False
    if isinstance(a, JNull):
        return True
    if isinstance(a, JBool) and isinstance(b, JBool):
        return a.value is b.value
    if isinstance(a, JInt) and isinstance(b, JInt):
        if check_lexemes and a.raw_lexeme != b.raw_lexeme:
            return False
        return a.value == b.value
    if isinstance(a, JFloat) and isinstance(b, JFloat):
        if check_lexemes and a.raw_lexeme != b.raw_lexeme:
            return False
        return a.value == b.value
    if isinstance(a, JString) and isinstance(b, JString):
        return a.value == b.value
    if isinstance(a, JArray) and isinstance(b, JArray):
        return len(a.items) == len(b.items) and all(
            json_values_equal_strict(
                x, y, check_key_order=check_key_order, check_lexemes=check_lexemes
            )
            for x, y in zip(a.items, b.items, strict=True)
        )
    if isinstance(a, JObject) and isinstance(b, JObject):
        if len(a.pairs) != len(b.pairs):
            return False
        if check_key_order or a.has_duplicate_keys or b.has_duplicate_keys:
            return all(
                ka == kb
                and json_values_equal_strict(
                    va, vb, check_key_order=check_key_order, check_lexemes=check_lexemes
                )
                for (ka, va), (kb, vb) in zip(a.pairs, b.pairs, strict=True)
            )
        amap = dict(a.pairs)
        bmap = dict(b.pairs)
        if set(amap.keys()) != set(bmap.keys()):
            return False
        return all(
            json_values_equal_strict(
                amap[k], bmap[k], check_key_order=check_key_order, check_lexemes=check_lexemes
            )
            for k in amap
        )
    return False
