"""Unit tests for lossless JSON AST, cut-set partitions, and cut-set ddmin shrinker."""

from __future__ import annotations

import pytest

from turnfuzz.engine.shrinker import shrink_cuts_ddmin
from turnfuzz.ir.json_ast import (
    JBool,
    JFloat,
    JInt,
    JObject,
    JsonParseError,
    JString,
    json_values_equal_strict,
    parse_json_lossless,
    serialize_json_lossless,
)
from turnfuzz.partitions.schedules import (
    MAX_EXHAUSTIVE_LEN,
    apply_cuts,
    generate_adversarial_partitions,
    generate_exhaustive_partitions,
    generate_tokenizer_realizable_partitions,
)


def test_lossless_json_preserves_duplicate_keys_and_strict_types() -> None:
    ast = parse_json_lossless('{"a":"00123","a":123,"flag":"true","b":true,"i":1,"f":1.0}')
    assert isinstance(ast, JObject)
    assert ast.has_duplicate_keys is True
    assert len(ast.pairs) == 6
    assert (
        serialize_json_lossless(ast) == '{"a":"00123","a":123,"flag":"true","b":true,"i":1,"f":1.0}'
    )

    # Strict type distinctions that Python equality blurs (1 == 1.0, True == 1)
    assert not json_values_equal_strict(
        JInt(1, "1"), JFloat(parse_json_lossless("1.0").value, "1.0")
    )  # type: ignore[union-attr]
    assert not json_values_equal_strict(JBool(True), JInt(1, "1"))
    assert not json_values_equal_strict(JString("00123"), JInt(123, "123"))

    # Duplicate key loss detected cleanly
    deduped = parse_json_lossless('{"a":123,"flag":"true","b":true,"i":1,"f":1.0}')
    assert not json_values_equal_strict(ast, deduped)


def test_lossless_json_rejects_invalid_rfc8259() -> None:
    for bad in ('{"a": 01}', '{"a": }', '{"a": "unterminated}', '{"a": 1} trailing'):
        with pytest.raises(JsonParseError):
            parse_json_lossless(bad)


def test_exhaustive_partitions_strict_bound_and_exact_count() -> None:
    data = b"abcdef"
    scheds = generate_exhaustive_partitions(data)
    assert len(scheds) == 1 << (len(data) - 1)
    for sc in scheds:
        assert b"".join(apply_cuts(data, sc.cuts)) == data

    with pytest.raises(ValueError):
        generate_exhaustive_partitions(b"x" * (MAX_EXHAUSTIVE_LEN + 1))


def test_adversarial_and_tokenizer_partitions_preserve_exact_bytes() -> None:
    wire = '<think>検索🚀</think><tool_call>{"name":"f","arguments":{"x":"a"}}</tool_call>'.encode()
    adv = generate_adversarial_partitions(wire, seed=7, random_count=5)
    assert len(adv) >= 10
    for sc in adv:
        assert b"".join(apply_cuts(wire, sc.cuts)) == wire

    # Tokenizer realizable spans
    spans = [(0, 7), (7, 17), (17, 25), (25, len(wire))]
    tok_scheds = generate_tokenizer_realizable_partitions(wire, spans, seed=7)
    for sc in tok_scheds:
        assert sc.tokenizer_realizable is True
        assert b"".join(apply_cuts(wire, sc.cuts)) == wire


def test_cut_set_ddmin_shrinker_achieves_exact_one_minimality() -> None:
    wire = b'<think>reason</think><tool_call>{"name":"fn","arguments":{}}</tool_call>'
    # Failure requires a cut strictly inside "</tool_call>" (index 63..74)
    target_start = wire.find(b"</tool_call>") + 1
    target_end = target_start + len(b"</tool_call>") - 2

    def predicate(cuts: tuple[int, ...]) -> bool:
        return any(target_start <= c <= target_end for c in cuts)

    initial = tuple(range(1, len(wire)))
    res = shrink_cuts_ddmin(wire, initial, predicate)
    assert res.is_one_minimal is True
    assert len(res.minimized_cuts) == 1
    assert res.minimized_chunk_count == 2
    assert res.shrink_ratio < 0.05
    assert b"".join(apply_cuts(wire, res.minimized_cuts)) == wire
