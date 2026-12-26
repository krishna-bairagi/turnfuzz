"""32-case TurnFuzzBench calibration suite measuring recall, FPR, exact FailureKind accuracy, throughput & shrink ratio."""

from __future__ import annotations

import time
from collections.abc import Iterable

from turnfuzz.engine.fuzzer import fuzz_adapter
from turnfuzz.ir.models import BenchCaseResult, BenchSummary, FailureKind, ProtocolFamily
from turnfuzz.parsers.mutants import MUTANT_METADATA, get_mutant_adapter
from turnfuzz.parsers.reference import ReferenceParserAdapter
from turnfuzz.templates.bpe_audit import audit_bpe_boundaries
from turnfuzz.templates.fixtures import TEMPLATE_FIXTURES, TOKENIZER_FIXTURES
from turnfuzz.templates.prefix_auditor import audit_template_full


def _sorted_nonzero(kinds: Iterable[FailureKind]) -> list[FailureKind]:
    unique: set[FailureKind] = {k for k in kinds if k != FailureKind.NONE}
    return sorted(unique, key=lambda x: x.value)


def run_benchmark(*, seed: int = 42, shrink: bool = True) -> BenchSummary:
    """Execute the full 32-case TurnFuzzBench suite across parsers, templates, and BPE tokenizers."""
    t0 = time.perf_counter()
    results: list[BenchCaseResult] = []
    shrink_ratios: list[float] = []
    total_streams = 0

    # ------------------------------------------------------------------
    # 1. 14 Parser Defect Cases (across all 5 wire protocol families)
    # ------------------------------------------------------------------
    for name, meta in MUTANT_METADATA.items():
        c_t0 = time.perf_counter()
        adapter = get_mutant_adapter(name)
        report = fuzz_adapter(adapter, seed=seed, random_partitions=6, shrink=shrink)
        total_streams += report.streams_executed
        detected_kinds = _sorted_nonzero(f.failure_kind for f in report.failures)
        expected_kinds: list[FailureKind] = [meta.expected_failure_kind]
        expected_set = set(expected_kinds)
        detected_set = set(detected_kinds)
        unexpected = _sorted_nonzero(detected_set - expected_set)
        case_ratios = [f.shrink.shrink_ratio for f in report.failures if f.shrink is not None]
        mean_r = round(sum(case_ratios) / len(case_ratios), 4) if case_ratios else None
        if mean_r is not None:
            shrink_ratios.append(mean_r)

        results.append(
            BenchCaseResult(
                case_id=f"parser_bug::{name}",
                category="parser_bug",
                expected_bug=True,
                expected_failure_kinds=expected_kinds,
                detected_bug=len(detected_kinds) > 0,
                detected_failure_kinds=detected_kinds,
                unexpected_failure_kinds=unexpected,
                exact_match=(detected_set == expected_set),
                streams_executed=report.streams_executed,
                shrink_ratio=mean_r,
                duration_ms=round((time.perf_counter() - c_t0) * 1000.0, 2),
                description=meta.description,
            )
        )

    # ------------------------------------------------------------------
    # 2. 5 Clean Reference Parser Controls (all 5 protocol families)
    # ------------------------------------------------------------------
    for proto in ProtocolFamily:
        c_t0 = time.perf_counter()
        adapter = ReferenceParserAdapter(proto)
        report = fuzz_adapter(adapter, seed=seed, random_partitions=6, shrink=shrink)
        total_streams += report.streams_executed
        detected_kinds = _sorted_nonzero(f.failure_kind for f in report.failures)
        results.append(
            BenchCaseResult(
                case_id=f"clean_parser::{proto.value}",
                category="clean_parser",
                expected_bug=False,
                expected_failure_kinds=[],
                detected_bug=len(detected_kinds) > 0,
                detected_failure_kinds=detected_kinds,
                unexpected_failure_kinds=list(detected_kinds),
                exact_match=(len(detected_kinds) == 0),
                streams_executed=report.streams_executed,
                duration_ms=round((time.perf_counter() - c_t0) * 1000.0, 2),
                description=f"Clean spec-faithful reference parser for {proto.value}.",
            )
        )

    # ------------------------------------------------------------------
    # 3. 8 Chat Template Cases (5 defective/hazard + 3 clean controls)
    # ------------------------------------------------------------------
    for tname, tfix in TEMPLATE_FIXTURES.items():
        c_t0 = time.perf_counter()
        treport = audit_template_full(tfix.source, template_name=tname)
        detected_kinds = _sorted_nonzero(f.failure_kind for f in treport.findings if not f.passed)
        expected_kinds = list(tfix.expected_failure_kinds)
        expected_bug = len(expected_kinds) > 0
        expected_set = set(expected_kinds)
        detected_set = set(detected_kinds)
        unexpected = _sorted_nonzero(detected_set - expected_set)
        results.append(
            BenchCaseResult(
                case_id=f"template::{tname}",
                category="template_bug" if expected_bug else "clean_template",
                expected_bug=expected_bug,
                expected_failure_kinds=expected_kinds,
                detected_bug=len(detected_kinds) > 0,
                detected_failure_kinds=detected_kinds,
                unexpected_failure_kinds=unexpected,
                exact_match=(detected_set == expected_set),
                duration_ms=round((time.perf_counter() - c_t0) * 1000.0, 2),
                description=tfix.description,
            )
        )

    # ------------------------------------------------------------------
    # 4. 5 BPE Tokenizer Boundary Cases (3 defective + 2 clean controls)
    # ------------------------------------------------------------------
    for bname, bfix in TOKENIZER_FIXTURES.items():
        c_t0 = time.perf_counter()
        bfindings = audit_bpe_boundaries(
            bfix.tokenizer,
            list(bfix.special_tokens),
            template_name=bname,
        )
        detected_kinds = _sorted_nonzero(f.failure_kind for f in bfindings if not f.passed)
        expected_kinds = list(bfix.expected_failure_kinds)
        expected_bug = len(expected_kinds) > 0
        expected_set = set(expected_kinds)
        detected_set = set(detected_kinds)
        unexpected = _sorted_nonzero(detected_set - expected_set)
        results.append(
            BenchCaseResult(
                case_id=f"bpe::{bname}",
                category="template_bug" if expected_bug else "clean_template",
                expected_bug=expected_bug,
                expected_failure_kinds=expected_kinds,
                detected_bug=len(detected_kinds) > 0,
                detected_failure_kinds=detected_kinds,
                unexpected_failure_kinds=unexpected,
                exact_match=(detected_set == expected_set),
                duration_ms=round((time.perf_counter() - c_t0) * 1000.0, 2),
                description=bfix.description,
            )
        )

    total_ms = max(0.001, (time.perf_counter() - t0) * 1000.0)
    bug_cases = [r for r in results if r.expected_bug]
    clean_cases = [r for r in results if not r.expected_bug]
    tp = sum(1 for r in bug_cases if r.detected_bug)
    fn = len(bug_cases) - tp
    fp = sum(1 for r in clean_cases if r.detected_bug)
    tn = len(clean_cases) - fp
    exact_bugs = sum(1 for r in bug_cases if r.exact_match)
    total_unexpected = sum(len(r.unexpected_failure_kinds) for r in results)

    return BenchSummary(
        total_cases=len(results),
        bug_cases=len(bug_cases),
        clean_cases=len(clean_cases),
        true_positives=tp,
        false_negatives=fn,
        true_negatives=tn,
        false_positives=fp,
        recall=round(tp / max(1, len(bug_cases)), 4),
        false_positive_rate=round(fp / max(1, len(clean_cases)), 4),
        exact_failure_kind_accuracy=round(exact_bugs / max(1, len(bug_cases)), 4),
        total_unexpected_diagnoses=total_unexpected,
        total_streams_executed=total_streams,
        overall_streams_per_sec=round(total_streams / (total_ms / 1000.0), 1),
        mean_shrink_ratio=round(sum(shrink_ratios) / len(shrink_ratios), 4)
        if shrink_ratios
        else None,
        total_duration_ms=round(total_ms, 2),
        cases=results,
    )
