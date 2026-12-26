"""Lossless, type-strict semantic comparator for ``ParsedTurnIR``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from turnfuzz.ir.json_ast import (
    JArray,
    JObject,
    JsonParseError,
    JsonValue,
    JString,
    json_values_equal_strict,
    parse_json_lossless,
)
from turnfuzz.ir.models import FailureKind, ParsedTurnIR


@dataclass(frozen=True)
class ComparisonResult:
    """Exact outcome of comparing an actual ``ParsedTurnIR`` against an expected one."""

    equal: bool
    failure_kind: FailureKind = FailureKind.NONE
    summary: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def _has_replacement_char(ir: ParsedTurnIR) -> bool:
    if "\ufffd" in ir.reasoning or "\ufffd" in ir.content:
        return True
    return any("\ufffd" in tc.name or "\ufffd" in tc.arguments_json for tc in ir.tool_calls)


def _diff_json_ast(
    expected: JsonValue,
    actual: JsonValue,
    path: str = "$",
) -> tuple[FailureKind, str, dict[str, Any]] | None:
    """Walk two lossless ``JsonValue`` ASTs and classify the exact root-cause mismatch."""
    if json_values_equal_strict(expected, actual):
        return None

    # UTF-8 replacement character inside string argument
    if (
        isinstance(expected, JString)
        and isinstance(actual, JString)
        and "\ufffd" in actual.value
        and "\ufffd" not in expected.value
    ):
        return (
            FailureKind.UTF8_BOUNDARY_CORRUPTION,
            f"UTF-8 replacement U+FFFD injected in argument string at {path}.",
            {"path": path, "expected": expected.value, "actual": actual.value},
        )

    # Strict type coercion (e.g. JString("00123") -> JInt(123), JString("true") -> JBool(True), JInt(1) -> JFloat(1.0))
    if type(expected) is not type(actual):
        return (
            FailureKind.ARGUMENT_TYPE_COERCION,
            f"Type coercion at {path}: expected {type(expected).__name__}, got {type(actual).__name__}.",
            {
                "path": path,
                "expected_type": type(expected).__name__,
                "actual_type": type(actual).__name__,
                "expected": expected.to_python(),
                "actual": actual.to_python(),
            },
        )

    if isinstance(expected, JArray) and isinstance(actual, JArray):
        if len(expected.items) != len(actual.items):
            return (
                FailureKind.ARGUMENT_VALUE_CORRUPTION,
                f"Array length mismatch at {path}: expected {len(expected.items)}, got {len(actual.items)}.",
                {
                    "path": path,
                    "expected_len": len(expected.items),
                    "actual_len": len(actual.items),
                },
            )
        for idx, (ex_i, ac_i) in enumerate(zip(expected.items, actual.items, strict=True)):
            sub = _diff_json_ast(ex_i, ac_i, f"{path}[{idx}]")
            if sub is not None:
                return sub
        return None

    if isinstance(expected, JObject) and isinstance(actual, JObject):
        exp_unique = {k for k, _ in expected.pairs}
        act_unique = {k for k, _ in actual.pairs}
        if (
            expected.has_duplicate_keys
            and exp_unique == act_unique
            and len(actual.pairs) < len(expected.pairs)
        ):
            return (
                FailureKind.DUPLICATE_KEY_LOSS,
                f"Duplicate JSON object keys silently collapsed at {path}: expected {len(expected.pairs)} pairs, got {len(actual.pairs)}.",
                {
                    "path": path,
                    "expected_pairs": len(expected.pairs),
                    "actual_pairs": len(actual.pairs),
                    "keys": [k for k, _ in expected.pairs],
                },
            )
        if exp_unique != act_unique:
            return (
                FailureKind.ARGUMENT_VALUE_CORRUPTION,
                f"Object keys mismatch at {path}: expected {sorted(exp_unique)}, got {sorted(act_unique)}.",
                {
                    "path": path,
                    "expected_keys": sorted(exp_unique),
                    "actual_keys": sorted(act_unique),
                },
            )
        if expected.has_duplicate_keys or actual.has_duplicate_keys:
            if len(expected.pairs) != len(actual.pairs):
                return (
                    FailureKind.DUPLICATE_KEY_LOSS,
                    f"Duplicate JSON pair count mismatch at {path}: expected {len(expected.pairs)}, got {len(actual.pairs)}.",
                    {
                        "path": path,
                        "expected_pairs": len(expected.pairs),
                        "actual_pairs": len(actual.pairs),
                    },
                )
            for idx, ((ek, ev), (ak, av)) in enumerate(
                zip(expected.pairs, actual.pairs, strict=True)
            ):
                if ek != ak:
                    return (
                        FailureKind.ARGUMENT_VALUE_CORRUPTION,
                        f"Duplicate-key object order mismatch at {path}[{idx}]: {ek!r} vs {ak!r}.",
                        {"path": f"{path}[{idx}]", "expected_key": ek, "actual_key": ak},
                    )
                sub = _diff_json_ast(ev, av, f"{path}.{ek}[{idx}]")
                if sub is not None:
                    return sub
            return None
        exp_map = dict(expected.pairs)
        act_map = dict(actual.pairs)
        for k in exp_map:
            sub = _diff_json_ast(exp_map[k], act_map[k], f"{path}.{k}")
            if sub is not None:
                return sub
        return None

    return (
        FailureKind.ARGUMENT_VALUE_CORRUPTION,
        f"Argument value mismatch at {path}: expected {expected.to_python()!r}, got {actual.to_python()!r}.",
        {"path": path, "expected": expected.to_python(), "actual": actual.to_python()},
    )


def compare_turns(expected: ParsedTurnIR, actual: ParsedTurnIR) -> ComparisonResult:
    """Semantically compare ``actual`` against ``expected`` (normalizing random call IDs).

    Precedence prioritizes root-cause diagnostics:
      1. UTF-8 replacement character injection (``\\ufffd``)
      2. Tool call count drop / duplication
      3. Tool name mismatch
      4. Lossless JSON AST diff (duplicate-key loss, type coercion, value corruption)
      5. Reasoning corruption & assistant content text leak
    """
    # 1. Root-cause UTF-8 boundary corruption (U+FFFD injected where expected had valid UTF-8)
    if _has_replacement_char(actual) and not _has_replacement_char(expected):
        return ComparisonResult(
            equal=False,
            failure_kind=FailureKind.UTF8_BOUNDARY_CORRUPTION,
            summary="UTF-8 replacement character (U+FFFD) detected in streamed parser output.",
            details={
                "expected_calls": len(expected.tool_calls),
                "actual_calls": len(actual.tool_calls),
                "actual_content_preview": actual.content[:120],
            },
        )

    # 2. Tool call cardinality
    if len(actual.tool_calls) < len(expected.tool_calls):
        return ComparisonResult(
            equal=False,
            failure_kind=FailureKind.DROPPED_TOOL_CALL,
            summary=f"Dropped tool call(s): expected {len(expected.tool_calls)}, got {len(actual.tool_calls)}.",
            details={
                "expected_calls": [tc.name for tc in expected.tool_calls],
                "actual_calls": [tc.name for tc in actual.tool_calls],
            },
        )
    if len(actual.tool_calls) > len(expected.tool_calls):
        return ComparisonResult(
            equal=False,
            failure_kind=FailureKind.DUPLICATED_TOOL_CALL,
            summary=f"Duplicated tool call(s): expected {len(expected.tool_calls)}, got {len(actual.tool_calls)}.",
            details={
                "expected_calls": [tc.name for tc in expected.tool_calls],
                "actual_calls": [tc.name for tc in actual.tool_calls],
            },
        )

    # 3 & 4. Per-call name and lossless JSON argument verification
    for idx, (exp_tc, act_tc) in enumerate(
        zip(expected.tool_calls, actual.tool_calls, strict=True)
    ):
        if exp_tc.name != act_tc.name:
            return ComparisonResult(
                equal=False,
                failure_kind=FailureKind.TOOL_NAME_MISMATCH,
                summary=f"Tool call #{idx} name mismatch: expected {exp_tc.name!r}, got {act_tc.name!r}.",
                details={"index": idx, "expected_name": exp_tc.name, "actual_name": act_tc.name},
            )
        try:
            exp_ast = parse_json_lossless(exp_tc.arguments_json)
        except JsonParseError as exc:
            return ComparisonResult(
                equal=False,
                failure_kind=FailureKind.ARGUMENT_VALUE_CORRUPTION,
                summary=f"Expected arguments JSON invalid at call #{idx}: {exc}",
                details={"index": idx, "expected_json": exp_tc.arguments_json},
            )
        try:
            act_ast = parse_json_lossless(act_tc.arguments_json)
        except JsonParseError as exc:
            return ComparisonResult(
                equal=False,
                failure_kind=FailureKind.ARGUMENT_VALUE_CORRUPTION,
                summary=f"Actual arguments JSON invalid at call #{idx}: {exc}",
                details={"index": idx, "actual_json": act_tc.arguments_json},
            )
        ast_diff = _diff_json_ast(exp_ast, act_ast, f"tool_calls[{idx}].arguments")
        if ast_diff is not None:
            kind, msg, det = ast_diff
            return ComparisonResult(equal=False, failure_kind=kind, summary=msg, details=det)

    # 5. Reasoning & assistant content fidelity
    if expected.reasoning.strip() != actual.reasoning.strip():
        return ComparisonResult(
            equal=False,
            failure_kind=FailureKind.REASONING_TEXT_CORRUPTION,
            summary="Reasoning (<think>) block mismatch between expected and actual output.",
            details={
                "expected_reasoning": expected.reasoning,
                "actual_reasoning": actual.reasoning,
            },
        )
    if expected.content.strip() != actual.content.strip():
        return ComparisonResult(
            equal=False,
            failure_kind=FailureKind.CONTENT_TEXT_LEAK,
            summary="Assistant content mismatch (possible protocol delimiter or text leak).",
            details={"expected_content": expected.content, "actual_content": actual.content},
        )

    return ComparisonResult(equal=True)
