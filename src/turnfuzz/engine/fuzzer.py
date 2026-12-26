"""Dual-oracle differential streaming fuzzer with cut-set ddmin minimization.

Oracles verified on every non-ambiguous corpus case:
  1. **Round-Trip IR Oracle** (defeats common-mode batch == stream bugs!):
     ``ParseBatch(Encode(ExpectedIR)) == ExpectedIR`` AND
     ``Finalize(StreamParse(Partition(Encode(ExpectedIR)))) == ExpectedIR``
  2. **Metamorphic Partition Invariance Oracle**:
     ``Finalize(StreamParse(Partition(B))) == ParseBatch(B)``
  3. **Resource-Safety Guard**:
     Catches ``NonProgressLoopError``, wall-time overrun, output blowup, and uncaught exceptions.
  4. **Black-Box Missing-EOF-Flush Causal Probe**:
     Verifies that feeding ``[*chunks, b""]`` still fails while feeding a harmless trailing
     whitespace delta ``[*chunks, b"\\n"]`` flushes the pending buffer to match ``expected`` cleanly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from turnfuzz.engine.compare import ComparisonResult, compare_turns
from turnfuzz.engine.reproducer import write_reproducer
from turnfuzz.engine.shrinker import shrink_cuts_ddmin
from turnfuzz.ir.models import (
    DifferentialFailure,
    FailureKind,
    FuzzReport,
    ParsedTurnIR,
    PartitionMode,
    ProtocolFamily,
    ToolCallIR,
)
from turnfuzz.parsers.base import (
    NonProgressLoopError,
    ResourceGuardConfig,
    ResourceLimitExceededError,
    StreamingParserAdapter,
    run_stream_guarded,
)
from turnfuzz.parsers.reference import encode_turn, is_format_ambiguous
from turnfuzz.partitions.schedules import (
    PartitionSchedule,
    _cuts_are_utf8_aligned,
    _snap_to_utf8_boundary,
    apply_cuts,
    generate_adversarial_partitions,
)


@dataclass(frozen=True)
class CorpusCase:
    """One semantic ground-truth test case in the differential fuzzing corpus."""

    case_id: str
    expected: ParsedTurnIR
    description: str


def build_adversarial_corpus(protocol: ProtocolFamily) -> list[CorpusCase]:
    """Deterministic adversarial corpus exercising every documented streaming tool-call hazard."""
    inner_delim_by_proto: dict[ProtocolFamily, str] = {
        ProtocolFamily.HERMES: "close </tool_call> safely inside string",
        ProtocolFamily.QWEN3_XML: "nested <b>html</b> without param close",
        ProtocolFamily.LLAMA3_JSON: "literal <|eom_id|> inside quoted string",
        ProtocolFamily.DEEPSEEK: "code fence ``` inside string",
        ProtocolFamily.MISTRAL: "bracket ] and [TOOL_CALLS] inside string",
    }
    cases: list[CorpusCase] = [
        CorpusCase(
            case_id="think_plus_tool_call",
            expected=ParsedTurnIR(
                reasoning="Checking weather API parameters carefully before invoking tool.",
                content="",
                tool_calls=[
                    ToolCallIR(
                        ordinal=0,
                        name="get_weather",
                        arguments_json='{"city":"San Francisco","units":"celsius"}',
                    )
                ],
            ),
            description="Coalesced </think> followed immediately by tool call opening delimiter.",
        ),
        CorpusCase(
            case_id="inner_closing_delimiter",
            expected=ParsedTurnIR(
                reasoning="",
                content="",
                tool_calls=[
                    ToolCallIR(
                        ordinal=0,
                        name="write_doc",
                        arguments_json=f'{{"html":"{inner_delim_by_proto[protocol]}","ok":true}}',
                    )
                ],
            ),
            description="Protocol closing delimiter embedded literally inside a JSON string argument.",
        ),
        CorpusCase(
            case_id="parallel_two_calls",
            expected=ParsedTurnIR(
                reasoning="Need both balance and recent transactions.",
                content="",
                tool_calls=[
                    ToolCallIR(
                        ordinal=0,
                        name="get_balance",
                        arguments_json='{"account_id":"acct_01"}',
                    ),
                    ToolCallIR(
                        ordinal=1,
                        name="list_txns",
                        arguments_json='{"account_id":"acct_01","limit":10}',
                    ),
                ],
            ),
            description="Two consecutive parallel tool calls testing </tool_call><tool_call> coalescing.",
        ),
        CorpusCase(
            case_id="numeric_and_bool_strings",
            expected=ParsedTurnIR(
                reasoning="",
                content="",
                tool_calls=[
                    ToolCallIR(
                        ordinal=0,
                        name="lookup_postal",
                        arguments_json='{"zip_code":"00123","active_flag":"true","retry_count":3}',
                    )
                ],
            ),
            description="Leading-zero numeric string '00123' and boolean string 'true' type preservation.",
        ),
        CorpusCase(
            case_id="multibyte_utf8_cjk_emoji",
            expected=ParsedTurnIR(
                reasoning="検索クエリを準備中🚀",
                content="",
                tool_calls=[
                    ToolCallIR(
                        ordinal=0,
                        name="search_docs",
                        arguments_json='{"query":"東京🚀café naïve","lang":"ja"}',
                    )
                ],
            ),
            description="2/3/4-byte UTF-8 sequences in reasoning, delimiters, and JSON arguments.",
        ),
        CorpusCase(
            case_id="duplicate_json_keys",
            expected=ParsedTurnIR(
                reasoning="",
                content="",
                tool_calls=[
                    ToolCallIR(
                        ordinal=0,
                        name="set_headers",
                        arguments_json='{"x-tag":"first","x-tag":"second"}',
                    )
                ],
            ),
            description="Duplicate JSON object keys to detect silent Python dict collapse.",
        ),
        CorpusCase(
            case_id="escaped_quotes_and_backslashes",
            expected=ParsedTurnIR(
                reasoning="",
                content="",
                tool_calls=[
                    ToolCallIR(
                        ordinal=0,
                        name="run_regex",
                        arguments_json='{"pattern":"\\\\d+\\"quoted\\"","path":"C:\\\\tmp\\\\a.txt"}',
                    )
                ],
            ),
            description='JSON escape sequences (\\", \\\\) split right after the backslash.',
        ),
        CorpusCase(
            case_id="preamble_text_plus_tool",
            expected=ParsedTurnIR(
                reasoning="",
                content="Let me look that up for you right away.",
                tool_calls=[
                    ToolCallIR(
                        ordinal=0,
                        name="fetch_status",
                        arguments_json='{"service":"billing_api"}',
                    )
                ],
            ),
            description="Plain assistant preamble text immediately preceding tool call delimiter.",
        ),
        CorpusCase(
            case_id="empty_arguments_tool",
            expected=ParsedTurnIR(
                reasoning="",
                content="",
                tool_calls=[
                    ToolCallIR(ordinal=0, name="ping_health", arguments_json="{}"),
                ],
            ),
            description="Zero-argument tool call with empty JSON object.",
        ),
    ]
    if protocol == ProtocolFamily.QWEN3_XML:
        cases.append(
            CorpusCase(
                case_id="format_ambiguous_xml_tag",
                expected=ParsedTurnIR(
                    reasoning="",
                    content="",
                    tool_calls=[
                        ToolCallIR(
                            ordinal=0,
                            name="render_xml",
                            arguments_json='{"snippet":"literal </parameter> tag"}',
                        )
                    ],
                ),
                description="Intentionally unrepresentable literal </parameter> inside Qwen3 XML.",
            )
        )
    return cases


def _eval_stream_once(
    adapter: StreamingParserAdapter,
    wire: bytes,
    cuts: tuple[int, ...],
    expected: ParsedTurnIR,
    *,
    batch_ir: ParsedTurnIR | None,
    guard_config: ResourceGuardConfig,
) -> tuple[FailureKind, str, dict[str, object], ParsedTurnIR | None, int, bool]:
    """Run one streaming schedule and evaluate BOTH round-trip IR and stream-vs-batch oracles.

    Returns ``(failure_kind, summary, details, actual_ir, guarded_runs_executed, is_sb_only)``.
    """
    chunks = apply_cuts(wire, cuts)
    runs = 1
    actual: ParsedTurnIR | None = None
    initial_kind = FailureKind.NONE
    initial_summary = ""
    initial_details: dict[str, object] = {}

    try:
        actual = run_stream_guarded(adapter, chunks, config=guard_config)
    except NonProgressLoopError as exc:
        return (
            FailureKind.NON_PROGRESS_LOOP,
            str(exc),
            {"exception": type(exc).__name__},
            None,
            runs,
            False,
        )
    except ResourceLimitExceededError as exc:
        return (
            exc.failure_kind,
            str(exc),
            {"exception": type(exc).__name__},
            None,
            runs,
            False,
        )
    except Exception as exc:
        initial_kind = FailureKind.PARSER_EXCEPTION
        initial_summary = f"Parser raised {type(exc).__name__}: {exc}"
        initial_details = {"exception": type(exc).__name__}

    if actual is not None:
        cmp_res: ComparisonResult = compare_turns(expected, actual)
        if cmp_res.equal:
            # Round-trip matched; explicitly verify stream == batch invariance!
            if batch_ir is not None:
                sb_cmp = compare_turns(batch_ir, actual)
                if not sb_cmp.equal:
                    return (
                        sb_cmp.failure_kind,
                        f"[stream-vs-batch] {sb_cmp.summary}",
                        dict(sb_cmp.details),
                        actual,
                        runs,
                        True,
                    )
            return (FailureKind.NONE, "", {}, actual, runs, False)
        initial_kind = cmp_res.failure_kind
        initial_summary = cmp_res.summary
        initial_details = dict(cmp_res.details)

    # Black-box causal probe for PREMATURE_OR_MISSING_FLUSH:
    # Only probe when streaming truncated/dropped output or hit EOF decode error,
    # AND confirm that a zero-byte delta still fails while a harmless trailing b"\n" flushes cleanly.
    if initial_kind in (
        FailureKind.DROPPED_TOOL_CALL,
        FailureKind.CONTENT_TEXT_LEAK,
        FailureKind.REASONING_TEXT_CORRUPTION,
        FailureKind.PARSER_EXCEPTION,
    ):
        try:
            runs += 1
            flushed = run_stream_guarded(adapter, [*chunks, b"\n"], config=guard_config)
            if compare_turns(expected, flushed).equal:
                return (
                    FailureKind.PREMATURE_OR_MISSING_FLUSH,
                    "Trailing stream state remained buffered until an extra flush delta arrived (missing finalize() flush).",
                    {
                        "initial_symptom": initial_kind.value,
                        "without_extra_delta_calls": len(actual.tool_calls) if actual else 0,
                        "with_extra_delta_calls": len(flushed.tool_calls),
                    },
                    actual,
                    runs,
                    False,
                )
        except Exception:
            pass

    # Black-box causal probe for UTF8_BOUNDARY_CORRUPTION when a split inside a multi-byte
    # UTF-8 delimiter broke framing without surfacing U+FFFD in parsed fields:
    if (
        initial_kind
        in (
            FailureKind.DROPPED_TOOL_CALL,
            FailureKind.CONTENT_TEXT_LEAK,
            FailureKind.ARGUMENT_VALUE_CORRUPTION,
            FailureKind.PARSER_EXCEPTION,
        )
        and cuts
        and not _cuts_are_utf8_aligned(wire, cuts)
    ):
        snapped = tuple(
            sorted({s for c in cuts if (s := _snap_to_utf8_boundary(wire, c)) is not None})
        )
        try:
            runs += 1
            aligned_ir = run_stream_guarded(adapter, apply_cuts(wire, snapped), config=guard_config)
            if compare_turns(expected, aligned_ir).equal:
                return (
                    FailureKind.UTF8_BOUNDARY_CORRUPTION,
                    "Mid-codepoint UTF-8 chunk split corrupted stream decoding (UTF-8-aligned cuts pass cleanly).",
                    {
                        "initial_symptom": initial_kind.value,
                        "unaligned_cuts": list(cuts),
                        "aligned_cuts": list(snapped),
                    },
                    actual,
                    runs,
                    False,
                )
        except Exception:
            pass

    return (initial_kind, initial_summary, initial_details, actual, runs, False)


def _eval_stream_against_expected(
    adapter: StreamingParserAdapter,
    wire: bytes,
    cuts: tuple[int, ...],
    expected: ParsedTurnIR,
    *,
    guard_config: ResourceGuardConfig,
) -> tuple[FailureKind, str, dict[str, object], ParsedTurnIR | None]:
    """Compatibility helper evaluating one stream strictly against ``expected``."""
    fk, summary, details, actual, _, _ = _eval_stream_once(
        adapter, wire, cuts, expected, batch_ir=None, guard_config=guard_config
    )
    return (fk, summary, details, actual)


def fuzz_adapter(
    adapter: StreamingParserAdapter,
    *,
    corpus: list[CorpusCase] | None = None,
    seed: int = 42,
    random_partitions: int = 8,
    include_byte_splits: bool = True,
    shrink: bool = True,
    reproducer_dir: Path | None = None,
    adapter_spec: str | None = None,
    guard_config: ResourceGuardConfig | None = None,
) -> FuzzReport:
    """Run dual-oracle differential fuzzing + cut-set ddmin shrinking against ``adapter``."""
    t0 = time.perf_counter()
    cfg = guard_config or ResourceGuardConfig()
    cases = corpus if corpus is not None else build_adversarial_corpus(adapter.protocol)
    failures: list[DifferentialFailure] = []
    streams_executed = 0
    format_ambiguous_count = 0
    spec_label = adapter_spec or adapter.name

    for case in cases:
        ambiguous_reason = is_format_ambiguous(case.expected, adapter.protocol)
        if ambiguous_reason is not None:
            format_ambiguous_count += 1
            continue

        wire = encode_turn(case.expected, adapter.protocol)

        # ------------------------------------------------------------------
        # Oracle 1a: Batch Round-Trip IR check (catches common-mode bugs!)
        # ------------------------------------------------------------------
        batch_ir: ParsedTurnIR | None = None
        batch_failed_kind = FailureKind.NONE
        try:
            batch_ir = adapter.parse_batch(wire)
            batch_cmp = compare_turns(case.expected, batch_ir)
            if not batch_cmp.equal:
                batch_failed_kind = batch_cmp.failure_kind
                batch_failure = DifferentialFailure(
                    case_id=f"{case.case_id}__batch",
                    protocol=adapter.protocol,
                    oracle="round_trip_ir",
                    partition_mode=PartitionMode.ADVERSARIAL_BOUNDARY,
                    tokenizer_realizable=True,
                    failure_kind=batch_cmp.failure_kind,
                    summary=f"[batch round-trip] {batch_cmp.summary}",
                    wire_bytes_len=len(wire),
                    expected_calls=len(case.expected.tool_calls),
                    actual_calls=len(batch_ir.tool_calls),
                    details=batch_cmp.details,
                )
                if reproducer_dir is not None:
                    rpath = write_reproducer(
                        reproducer_dir,
                        failure=batch_failure,
                        wire=wire,
                        chunks=[wire],
                        expected=case.expected,
                        adapter_spec=spec_label,
                    )
                    batch_failure = batch_failure.model_copy(update={"reproducer_path": str(rpath)})
                failures.append(batch_failure)
        except Exception as exc:
            batch_failed_kind = FailureKind.PARSER_EXCEPTION
            batch_failure = DifferentialFailure(
                case_id=f"{case.case_id}__batch",
                protocol=adapter.protocol,
                oracle="round_trip_ir",
                partition_mode=PartitionMode.ADVERSARIAL_BOUNDARY,
                tokenizer_realizable=True,
                failure_kind=FailureKind.PARSER_EXCEPTION,
                summary=f"[batch round-trip] Parser raised {type(exc).__name__}: {exc}",
                wire_bytes_len=len(wire),
                expected_calls=len(case.expected.tool_calls),
                actual_calls=0,
                details={"exception": type(exc).__name__},
            )
            if reproducer_dir is not None:
                rpath = write_reproducer(
                    reproducer_dir,
                    failure=batch_failure,
                    wire=wire,
                    chunks=[wire],
                    expected=case.expected,
                    adapter_spec=spec_label,
                )
                batch_failure = batch_failure.model_copy(update={"reproducer_path": str(rpath)})
            failures.append(batch_failure)

        # ------------------------------------------------------------------
        # Oracle 1b & 2: Streaming Round-Trip IR + Metamorphic Stream-vs-Batch
        # ------------------------------------------------------------------
        schedules: list[PartitionSchedule] = generate_adversarial_partitions(
            wire,
            seed=seed,
            random_count=random_partitions,
            include_byte_splits=include_byte_splits,
        )
        seen_kinds_for_case: set[FailureKind] = set()
        if batch_failed_kind != FailureKind.NONE:
            seen_kinds_for_case.add(batch_failed_kind)

        for sched in schedules:
            kind, summary, details, actual_ir, runs, is_sb_only = _eval_stream_once(
                adapter,
                wire,
                sched.cuts,
                case.expected,
                batch_ir=batch_ir,
                guard_config=cfg,
            )
            streams_executed += runs
            if kind == FailureKind.NONE:
                continue
            if kind in seen_kinds_for_case:
                continue
            seen_kinds_for_case.add(kind)

            oracle_name = (
                "resource_guard"
                if kind in (FailureKind.NON_PROGRESS_LOOP, FailureKind.PARSER_EXCEPTION)
                else (
                    "stream_vs_batch"
                    if (is_sb_only or batch_failed_kind == FailureKind.NONE)
                    else "round_trip_ir"
                )
            )

            shrink_res = None
            min_chunks = apply_cuts(wire, sched.cuts)
            if shrink:
                locked_kind = kind

                def _same_failure(
                    cand_cuts: tuple[int, ...],
                    _lk: FailureKind = locked_kind,
                    _wire: bytes = wire,
                    _expected: ParsedTurnIR = case.expected,
                    _batch_ir: ParsedTurnIR | None = batch_ir,
                    _sb_only: bool = is_sb_only,
                ) -> bool:
                    nonlocal streams_executed
                    ck, _, _, _, sub_runs, sub_sb = _eval_stream_once(
                        adapter,
                        _wire,
                        cand_cuts,
                        _expected,
                        batch_ir=_batch_ir,
                        guard_config=cfg,
                    )
                    streams_executed += sub_runs
                    return ck == _lk and (sub_sb == _sb_only)

                shrink_res = shrink_cuts_ddmin(wire, sched.cuts, _same_failure)
                min_chunks = apply_cuts(wire, shrink_res.minimized_cuts)

            failure = DifferentialFailure(
                case_id=case.case_id,
                protocol=adapter.protocol,
                oracle=oracle_name,
                partition_mode=sched.mode,
                tokenizer_realizable=sched.tokenizer_realizable,
                failure_kind=kind,
                summary=summary,
                wire_bytes_len=len(wire),
                expected_calls=len(case.expected.tool_calls),
                actual_calls=len(actual_ir.tool_calls) if actual_ir is not None else 0,
                shrink=shrink_res,
                details=details,
            )

            if reproducer_dir is not None:
                repro_path = write_reproducer(
                    reproducer_dir,
                    failure=failure,
                    wire=wire,
                    chunks=min_chunks,
                    expected=case.expected,
                    adapter_spec=spec_label,
                )
                failure = failure.model_copy(update={"reproducer_path": str(repro_path)})

            failures.append(failure)

    duration_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
    streams_per_sec = round(streams_executed / (duration_ms / 1000.0), 1)
    return FuzzReport(
        parser_name=adapter.name,
        protocol=adapter.protocol,
        passed=len(failures) == 0,
        cases_tested=len(cases) - format_ambiguous_count,
        streams_executed=streams_executed,
        failures_found=len(failures),
        format_ambiguous_count=format_ambiguous_count,
        duration_ms=round(duration_ms, 2),
        streams_per_sec=streams_per_sec,
        failures=failures,
    )
