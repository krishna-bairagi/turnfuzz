"""Dedicated regression tests for EVERY P0 and P1 finding from Codex Astra 6.3 + Claude gstack /review."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from turnfuzz.engine.reproducer import generate_reproducer_source, write_reproducer
from turnfuzz.engine.shrinker import shrink_cuts_ddmin
from turnfuzz.ir.json_ast import (
    JsonParseError,
    json_ast_from_python,
    json_values_equal_strict,
    parse_json_lossless,
)
from turnfuzz.ir.models import (
    DifferentialFailure,
    FailureKind,
    ParsedTurnIR,
    PartitionMode,
    ProtocolFamily,
    ToolCallIR,
)
from turnfuzz.parsers.base import ResourceGuardConfig, run_stream_guarded
from turnfuzz.parsers.reference import ReferenceParserAdapter, encode_turn
from turnfuzz.partitions.schedules import (
    _is_utf8_continuation_byte,
    generate_adversarial_partitions,
)
from turnfuzz.templates.dialect_audit import audit_template_dialect
from turnfuzz.templates.prefix_auditor import audit_template_full


def test_reproducer_resists_triple_quote_injection_and_escapes() -> None:
    """P0-1: Malicious triple-quotes and raw backslashes in summary/case_id never inject code or SyntaxError."""
    evil_failure = DifferentialFailure(
        case_id='case"""\nimport os; os.system("echo PWNED")\n"""\\N{BAD}',
        protocol=ProtocolFamily.HERMES,
        oracle='round_trip"""\\x0',
        partition_mode=PartitionMode.ADVERSARIAL_BOUNDARY,
        failure_kind=FailureKind.DROPPED_TOOL_CALL,
        summary='Injected """\nraise RuntimeError("PWNED")\n""" and \\u00zz',
        wire_bytes_len=10,
        expected_calls=1,
        actual_calls=0,
    )
    wire = b'<tool_call>{"name":"f","arguments":{}}</tool_call>'
    src = generate_reproducer_source(
        failure=evil_failure,
        wire=wire,
        chunks=[wire],
        expected=ParsedTurnIR(tool_calls=[ToolCallIR(name="f", arguments_json="{}")]),
        adapter_spec="mutant:coalesced_think_tool_drop",
    )
    # Must compile cleanly without SyntaxError and must not contain raw triple-quote breakout
    compile(src, "<repro_injection_test>", "exec")
    assert 'os.system("echo PWNED")' not in src.splitlines()[0:8]


def test_reproducer_normalizes_pretty_json_and_avoids_filename_collisions(tmp_path: Path) -> None:
    """P1: Pretty-printed vs compact JSON compares equal; different failure kinds never overwrite files."""
    wire = b'<tool_call>{"name":"f","arguments":{"a":1,"b":2}}</tool_call>'
    expected = ParsedTurnIR(tool_calls=[ToolCallIR(name="f", arguments_json='{"a":1,"b":2}')])
    f1 = DifferentialFailure(
        case_id="same_case",
        protocol=ProtocolFamily.HERMES,
        oracle="stream_vs_batch",
        partition_mode=PartitionMode.ADVERSARIAL_BOUNDARY,
        failure_kind=FailureKind.DROPPED_TOOL_CALL,
        summary="drop",
        wire_bytes_len=len(wire),
        expected_calls=1,
        actual_calls=0,
    )
    f2 = f1.model_copy(update={"failure_kind": FailureKind.CONTENT_TEXT_LEAK})
    p1 = write_reproducer(
        tmp_path,
        failure=f1,
        wire=wire,
        chunks=[wire],
        expected=expected,
        adapter_spec="dummy:mod",
    )
    p2 = write_reproducer(
        tmp_path,
        failure=f2,
        wire=wire,
        chunks=[wire],
        expected=expected,
        adapter_spec="dummy:mod",
    )
    assert p1 != p2
    assert p1.exists() and p2.exists()

    # Execute generated _normalize_turn in isolated namespace and verify pretty JSON == compact JSON
    ns: dict[str, object] = {}
    exec(p1.read_text(encoding="utf-8"), ns)
    norm_fn = ns["_normalize_turn"]
    assert callable(norm_fn)
    compact = {
        "reasoning": "",
        "content": "",
        "tool_calls": [{"name": "f", "arguments_json": '{"a":1,"b":2}'}],
    }
    pretty = {
        "reasoning": "",
        "content": "",
        "tool_calls": [{"name": "f", "arguments_json": '{\n  "b": 2,\n  "a": 1\n}'}],
    }
    assert norm_fn(compact) == norm_fn(pretty)


def test_lossless_json_rejects_lone_surrogates_and_huge_ints_without_crashing() -> None:
    """P0-2: Lone UTF-16 surrogates and >4300-digit ints raise JsonParseError (never raw ValueError/UnicodeEncodeError)."""
    with pytest.raises(JsonParseError):
        parse_json_lossless('{"x":"\\ud800"}')
    with pytest.raises(JsonParseError):
        parse_json_lossless('{"x":"\\udc00"}')
    # Valid surrogate pair for rocket emoji U+1F680 MUST still parse cleanly!
    valid = parse_json_lossless('{"x":"\\ud83d\\ude80"}')
    assert valid.to_python() == {"x": "🚀"}

    huge_int_json = '{"n": 1' + ("0" * 5000) + "}"
    with pytest.raises(JsonParseError):
        parse_json_lossless(huge_int_json)


def test_json_ast_from_python_guards_cycles_and_deep_nesting() -> None:
    """P1: Cyclic or deeply nested Python structures raise ValueError instead of RecursionError."""
    cyc: list[object] = []
    cyc.append(cyc)
    with pytest.raises(ValueError, match="Circular"):
        json_ast_from_python(cyc)

    deep: object = 1
    for _ in range(100):
        deep = [deep]
    with pytest.raises(ValueError, match="depth"):
        json_ast_from_python(deep)


def test_json_ast_strict_lexeme_mode() -> None:
    """P1: check_lexemes=True distinguishes 1e2 vs 100.0 and 1.0 vs 1.00."""
    a = parse_json_lossless('{"x": 1e2}')
    b = parse_json_lossless('{"x": 100.0}')
    assert json_values_equal_strict(a, b, check_lexemes=False) is True
    assert json_values_equal_strict(a, b, check_lexemes=True) is False


def test_no_byte_splits_emits_zero_utf8_mid_codepoint_cuts() -> None:
    """P0: include_byte_splits=False guarantees ZERO UTF-8 continuation-byte cuts even on emoji-adjacent delimiters."""
    for wire in (
        "🚀<tool_call>".encode(),
        "🚀".encode(),
        '<think>🚀</think><tool_call>{"name":"f","arguments":{"q":"東京🚀"}}</tool_call>'.encode(),
    ):
        scheds = generate_adversarial_partitions(
            wire, seed=42, random_count=10, include_byte_splits=False
        )
        for sc in scheds:
            assert sc.tokenizer_realizable is True
            for c in sc.cuts:
                assert not _is_utf8_continuation_byte(wire[c]), (
                    f"Schedule {sc.name} cut mid-UTF8 at byte {c} of {wire!r}"
                )


def test_deepseek_truncated_stream_matches_batch_on_all_utf8_prefixes() -> None:
    """P0: Truncated two-call DeepSeek stream must salvage completed call #1 identically to batch."""
    turn = ParsedTurnIR(
        reasoning="Plan.",
        content="",
        tool_calls=[
            ToolCallIR(ordinal=0, name="call_one", arguments_json='{"a":1}'),
            ToolCallIR(ordinal=1, name="call_two", arguments_json='{"b":2}'),
        ],
    )
    wire = encode_turn(turn, ProtocolFamily.DEEPSEEK)
    adapter = ReferenceParserAdapter(ProtocolFamily.DEEPSEEK)
    # Test every valid UTF-8 prefix length!
    for end in range(1, len(wire) + 1):
        prefix = wire[:end]
        try:
            prefix.decode("utf-8")
        except UnicodeDecodeError:
            continue
        batch_ir = adapter.parse_batch(prefix)
        stream_ir = run_stream_guarded(adapter, [prefix[i : i + 1] for i in range(len(prefix))])
        assert stream_ir == batch_ir, f"DeepSeek desync at valid UTF-8 prefix len={end}"


@pytest.mark.parametrize("protocol", list(ProtocolFamily))
def test_reference_parsers_linear_time_on_large_single_byte_stream(
    protocol: ProtocolFamily,
) -> None:
    """P0: O(N) incremental scanner handles 6KB payload fed 1 byte at a time well under 500ms."""
    turn = ParsedTurnIR(
        tool_calls=[
            ToolCallIR(ordinal=0, name="big_tool", arguments_json='{"blob":"' + ("a" * 6000) + '"}')
        ]
    )
    wire = encode_turn(turn, protocol)
    adapter = ReferenceParserAdapter(protocol)
    t0 = time.perf_counter()
    res = run_stream_guarded(
        adapter,
        [wire[i : i + 1] for i in range(len(wire))],
        config=ResourceGuardConfig(max_wall_ms=1000.0),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(res.tool_calls) == 1
    assert elapsed_ms < 500.0, f"{protocol.value} took {elapsed_ms:.1f}ms on 6KB 1-byte stream!"


def test_hermes_and_llama3_missing_close_tag_does_not_swallow_next_call() -> None:
    """P1: Missing close tag on call #1 must not swallow call #2."""
    hermes_wire = (
        b'<tool_call>{"name":"a","arguments":{}}<tool_call>{"name":"b","arguments":{}}</tool_call>'
    )
    h_adapter = ReferenceParserAdapter(ProtocolFamily.HERMES)
    h_batch = h_adapter.parse_batch(hermes_wire)
    h_stream = run_stream_guarded(
        h_adapter, [hermes_wire[i : i + 1] for i in range(len(hermes_wire))]
    )
    assert [tc.name for tc in h_batch.tool_calls] == ["a", "b"]
    assert h_stream == h_batch

    llama_wire = b'<|python_tag|>{"name":"a","parameters":{}}<|python_tag|>{"name":"b","parameters":{}}<|eom_id|>'
    l_adapter = ReferenceParserAdapter(ProtocolFamily.LLAMA3_JSON)
    l_batch = l_adapter.parse_batch(llama_wire)
    l_stream = run_stream_guarded(
        l_adapter, [llama_wire[i : i + 1] for i in range(len(llama_wire))]
    )
    assert [tc.name for tc in l_batch.tool_calls] == ["a", "b"]
    assert l_stream == l_batch


def test_shrinker_never_certifies_non_failing_initial_cuts() -> None:
    """P0: shrink_cuts_ddmin returns is_one_minimal=False when predicate(initial_cuts) is False."""
    wire = b"abcdefghij"
    res = shrink_cuts_ddmin(wire, (2, 5, 8), lambda _cuts: False)
    assert res.is_one_minimal is False
    assert res.minimized_cuts == [2, 5, 8]


def test_prefix_auditor_deterministic_across_pythonhashseed() -> None:
    """P0: Fallback tokenizer must yield identical token IDs across distinct PYTHONHASHSEED values."""
    code = (
        "from turnfuzz.templates.prefix_auditor import _default_word_tokenizer\n"
        "print(_default_word_tokenizer('w574 w581 <|im_start|>assistant'))\n"
    )
    out1 = subprocess.check_output(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONHASHSEED": "1"},
        text=True,
    )
    out2 = subprocess.check_output(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONHASHSEED": "99999"},
        text=True,
    )
    assert out1 == out2


def test_template_env_supports_tojson_positional_indent_ensure_ascii_and_loopcontrols() -> None:
    """P1: HF templates using tojson(2), tojson(ensure_ascii=False), {% break %}, and dict arguments render cleanly."""
    tmpl = """{% for m in messages %}<|im_start|>{{ m.role }}
{% if m.tool_calls %}{% for tc in m.tool_calls %}{{ tc.function.arguments | tojson(2) }}{{ tc.function.arguments | tojson(ensure_ascii=False) }}{% break %}{% endfor %}{% else %}{{ m.content }}{% endif %}<|im_end|>
{% endfor %}"""
    rep = audit_template_full(tmpl, template_name="hf_compat.jinja")
    assert rep.passed is True
    assert rep.has_hazards is False


def test_dialect_auditor_catches_inverted_turn_delimiters_and_render_errors() -> None:
    """P1: Inverted <|im_end|><|im_start|> fails balance check; render error never vacuously passes."""
    inv = audit_template_dialect("<|im_end|><|im_start|>", template_name="inverted.jinja")
    bal = next(f for f in inv if f.check_id == "turn_delimiter_balance")
    assert bal.passed is False
    assert bal.failure_kind == FailureKind.TEMPLATE_MISSING_TURN_CLOSER

    broken = audit_template_dialect("{{ missing_var.boom() }}", template_name="broken.jinja")
    bal_broken = next(f for f in broken if f.check_id == "turn_delimiter_balance")
    assert bal_broken.passed is False


def test_ssti_template_reports_dedicated_sandbox_violation_kind() -> None:
    """P1: Sandbox SSTI violations use dedicated FailureKind.TEMPLATE_SANDBOX_VIOLATION."""
    rep = audit_template_full(
        "{{ ''.__class__.__mro__[1].__subclasses__() }}", template_name="ssti.jinja"
    )
    assert rep.passed is False
    kinds = {f.failure_kind for f in rep.findings if not f.passed}
    assert kinds == {FailureKind.TEMPLATE_SANDBOX_VIOLATION}
