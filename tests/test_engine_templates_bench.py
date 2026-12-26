"""Tests for reference parsers, 14 defect mutants, reproducer isolation, templates, BPE, SARIF/HTML, and TurnFuzzBench."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from turnfuzz.bench.suite import run_benchmark
from turnfuzz.cli import app
from turnfuzz.engine.fuzzer import fuzz_adapter
from turnfuzz.ir.models import FailureKind, ParsedTurnIR, ProtocolFamily, ToolCallIR
from turnfuzz.parsers.mutants import MUTANT_METADATA, get_mutant_adapter
from turnfuzz.parsers.reference import ReferenceParserAdapter, encode_turn, is_format_ambiguous
from turnfuzz.report.html_report import render_html_report
from turnfuzz.report.sarif import fuzz_report_to_sarif, template_report_to_sarif
from turnfuzz.templates.bpe_audit import audit_bpe_boundaries
from turnfuzz.templates.fixtures import TEMPLATE_FIXTURES, TOKENIZER_FIXTURES
from turnfuzz.templates.prefix_auditor import audit_template_full


@pytest.mark.parametrize("protocol", list(ProtocolFamily))
def test_reference_parsers_pass_all_schedules_zero_false_positives(
    protocol: ProtocolFamily,
) -> None:
    adapter = ReferenceParserAdapter(protocol)
    report = fuzz_adapter(adapter, seed=42, random_partitions=6, shrink=True)
    assert report.passed is True
    assert report.failures_found == 0
    if protocol == ProtocolFamily.QWEN3_XML:
        assert report.format_ambiguous_count >= 1


def test_format_ambiguous_detection_for_qwen3_and_think() -> None:
    amb_qwen = ParsedTurnIR(
        tool_calls=[ToolCallIR(name="f", arguments_json='{"x":"hello </parameter> world"}')]
    )
    assert is_format_ambiguous(amb_qwen, ProtocolFamily.QWEN3_XML) is not None
    # Same JSON string is 100% unambiguous in Hermes!
    assert is_format_ambiguous(amb_qwen, ProtocolFamily.HERMES) is None

    amb_think = ParsedTurnIR(reasoning="oops </think> inside reasoning")
    assert is_format_ambiguous(amb_think, ProtocolFamily.HERMES) is not None


@pytest.mark.parametrize("mutant_name", sorted(MUTANT_METADATA))
def test_every_mutant_detected_with_exact_failure_kind(mutant_name: str) -> None:
    meta = MUTANT_METADATA[mutant_name]
    adapter = get_mutant_adapter(mutant_name)
    report = fuzz_adapter(adapter, seed=42, random_partitions=6, shrink=True)
    assert report.passed is False
    detected = {f.failure_kind for f in report.failures}
    assert detected == {meta.expected_failure_kind}, (
        f"Mutant {mutant_name}: expected {{{meta.expected_failure_kind}}}, got {detected}"
    )


def test_reproducer_has_zero_turnfuzz_dependency_and_executes(tmp_path: Path) -> None:
    adapter = get_mutant_adapter("coalesced_think_tool_drop")
    report = fuzz_adapter(
        adapter,
        seed=42,
        random_partitions=4,
        shrink=True,
        reproducer_dir=tmp_path,
        adapter_spec="mutant:coalesced_think_tool_drop",
    )
    assert report.failures
    repro_path = Path(report.failures[0].reproducer_path or "")
    assert repro_path.exists()
    src = repro_path.read_text(encoding="utf-8")
    assert "import turnfuzz" not in src
    assert "from turnfuzz" not in src

    # Execute generated reproducer in a subprocess with sys.modules['turnfuzz'] = None!
    code = (
        "import runpy, sys\n"
        "sys.modules['turnfuzz'] = None\n"
        f"sys.argv = [{str(repro_path)!r}]\n"
        "try:\n"
        f"    runpy.run_path({str(repro_path)!r}, run_name='__main__')\n"
        "except SystemExit as e:\n"
        "    sys.exit(e.code)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 1
    assert "Reproducer bundle" in proc.stdout


def test_template_audits_sandbox_security_and_dialect_accuracy() -> None:
    # Clean namespace template MUST pass cleanly (never flag valid namespace!)
    clean_rep = audit_template_full(
        TEMPLATE_FIXTURES["clean_hermes_namespace"].source,
        template_name="clean_hermes_namespace",
    )
    assert clean_rep.passed is True
    assert clean_rep.has_hazards is False

    # Historical <think> stripping -> warning-level PREFIX_MONOTONICITY_HAZARD (passed=True, has_hazards=True)
    hazard_rep = audit_template_full(
        TEMPLATE_FIXTURES["think_stripping_prefix_hazard"].source,
        template_name="think_stripping_prefix_hazard",
    )
    assert hazard_rep.passed is True
    assert hazard_rep.has_hazards is True
    assert any(
        f.failure_kind == FailureKind.PREFIX_MONOTONICITY_HAZARD for f in hazard_rep.findings
    )

    # SSTI attack template -> blocked safely by SandboxedEnvironment
    ssti_rep = audit_template_full(
        TEMPLATE_FIXTURES["ssti_sandbox_block"].source,
        template_name="ssti_sandbox_block",
    )
    assert ssti_rep.passed is False
    assert any(
        "sandbox" in f.summary.lower() or "ssti" in f.summary.lower() for f in ssti_rep.findings
    )


def test_bpe_boundary_audits_all_three_probes() -> None:
    for name, bfix in TOKENIZER_FIXTURES.items():
        findings = audit_bpe_boundaries(
            bfix.tokenizer, list(bfix.special_tokens), template_name=name
        )
        detected = {f.failure_kind for f in findings if not f.passed}
        assert detected == set(bfix.expected_failure_kinds)


def test_sarif_and_html_reporters_and_escaping() -> None:
    adapter = get_mutant_adapter("coalesced_think_tool_drop")
    report = fuzz_adapter(adapter, seed=42, random_partitions=4, shrink=True)
    sarif = fuzz_report_to_sarif(report)
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) >= 1

    html_doc = render_html_report(report)
    assert "<!DOCTYPE html>" in html_doc
    assert "http://" not in html_doc and "https://" not in html_doc  # Zero CDN!
    assert "&lt;/think&gt;" in html_doc or "&lt;tool_call&gt;" in html_doc  # Properly HTML-escaped!

    trep = audit_template_full(
        TEMPLATE_FIXTURES["missing_turn_closer"].source, template_name="m.jinja"
    )
    tsarif = template_report_to_sarif(trep)
    assert tsarif["version"] == "2.1.0"
    assert len(tsarif["runs"][0]["results"]) == 1


def test_turnfuzzbench_full_32_cases_perfect_calibration() -> None:
    summary = run_benchmark(seed=42, shrink=True)
    assert summary.total_cases == 32
    assert summary.recall == 1.0
    assert summary.false_positive_rate == 0.0
    assert summary.exact_failure_kind_accuracy == 1.0
    assert summary.total_unexpected_diagnoses == 0
    assert summary.total_streams_executed > 1000
    assert summary.mean_shrink_ratio is not None


def test_ddmin_shrinks_byte_level_mutant_traces_to_two_chunks() -> None:
    from turnfuzz.engine.fuzzer import _eval_stream_against_expected
    from turnfuzz.engine.shrinker import shrink_cuts_ddmin
    from turnfuzz.parsers.base import ResourceGuardConfig

    adapter = get_mutant_adapter("duplicated_call_on_split")
    turn = ParsedTurnIR(
        reasoning="Checking account.",
        content="",
        tool_calls=[
            ToolCallIR(name="get_balance", arguments_json='{"account_id":"acct_01"}'),
        ],
    )
    wire = encode_turn(turn, ProtocolFamily.HERMES)
    all_cuts = tuple(range(1, len(wire)))
    cfg = ResourceGuardConfig()

    def _pred(cuts: tuple[int, ...]) -> bool:
        fk, _, _, _ = _eval_stream_against_expected(adapter, wire, cuts, turn, guard_config=cfg)
        return fk == FailureKind.DUPLICATED_TOOL_CALL

    res = shrink_cuts_ddmin(wire, all_cuts, _pred)
    assert res.is_one_minimal is True
    assert res.original_chunk_count == len(wire)
    assert res.minimized_chunk_count == 2
    assert res.shrink_ratio < 0.03


def test_cli_smoke_and_zero_pytest_import_in_core() -> None:
    runner = CliRunner()
    res_demo = runner.invoke(app, ["demo"])
    assert res_demo.exit_code == 0

    res_list = runner.invoke(app, ["list"])
    assert res_list.exit_code == 0
    assert "coalesced_think_tool_drop" in res_list.output

    res_clean = runner.invoke(app, ["fuzz", "--adapter", "reference:hermes"])
    assert res_clean.exit_code == 0

    res_bug = runner.invoke(app, ["fuzz", "--adapter", "mutant:coalesced_think_tool_drop"])
    assert res_bug.exit_code == 1

    # Verify importing turnfuzz works cleanly WITHOUT pytest installed
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['pytest']=None; import turnfuzz; print(turnfuzz.__version__)",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "0.1.0" in proc.stdout


def test_encode_turn_roundtrip_all_protocols() -> None:
    turn = ParsedTurnIR(
        reasoning="Step 1: check city",
        content="Calling tool now.",
        tool_calls=[
            ToolCallIR(
                name="get_weather", arguments_json='{"city":"Tokyo","zip":"00123","ok":true}'
            )
        ],
    )
    for proto in ProtocolFamily:
        wire = encode_turn(turn, proto)
        parsed = ReferenceParserAdapter(proto).parse_batch(wire)
        assert parsed.reasoning == turn.reasoning
        assert parsed.content == turn.content
        assert len(parsed.tool_calls) == 1
        assert json.loads(parsed.tool_calls[0].arguments_json) == json.loads(
            turn.tool_calls[0].arguments_json
        )
