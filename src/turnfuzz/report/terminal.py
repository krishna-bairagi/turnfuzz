"""Rich terminal formatters for TurnFuzz reports."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from turnfuzz.ir.models import BenchSummary, FuzzReport, TemplateAuditReport


def print_fuzz_report(report: FuzzReport, *, console: Console | None = None) -> None:
    con = console or Console()
    status = "[bold green]PASS[/bold green]" if report.passed else "[bold red]FAIL[/bold red]"
    header = (
        f"[bold]Parser:[/bold] {report.parser_name}   "
        f"[bold]Protocol:[/bold] {report.protocol.value}   "
        f"[bold]Status:[/bold] {status}\n"
        f"[bold]Cases:[/bold] {report.cases_tested}   "
        f"[bold]Streams:[/bold] {report.streams_executed:,} ({report.streams_per_sec:,.1f} streams/s)   "
        f"[bold]Failures:[/bold] {report.failures_found}   "
        f"[bold]Format-Ambiguous:[/bold] {report.format_ambiguous_count}   "
        f"[bold]Time:[/bold] {report.duration_ms:.1f} ms"
    )
    con.print(Panel(header, title="TurnFuzz Differential Parser Report", border_style="cyan"))

    if not report.failures:
        con.print(
            "[green]All streaming partition schedules & round-trip IR checks passed cleanly.[/green]"
        )
        return

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Case")
    table.add_column("Oracle")
    table.add_column("FailureKind")
    table.add_column("ddmin Shrink")
    table.add_column("Minimized Chunks / Summary")

    for f in report.failures:
        if f.shrink is not None:
            one_min = "1-min" if f.shrink.is_one_minimal else "partial"
            shrink_txt = (
                f"{f.shrink.original_chunk_count} -> {f.shrink.minimized_chunk_count} "
                f"({f.shrink.shrink_ratio:.2%}, {one_min})"
            )
            chunks_preview = " | ".join(repr(c[:36]) for c in f.shrink.minimized_chunks_repr[:4])
            detail = f"{f.summary}\n[dim]Chunks: {chunks_preview}[/dim]"
        else:
            shrink_txt = "-"
            detail = f.summary
        table.add_row(f.case_id, f.oracle, f"[red]{f.failure_kind.value}[/red]", shrink_txt, detail)
    con.print(table)


def print_template_report(report: TemplateAuditReport, *, console: Console | None = None) -> None:
    con = console or Console()
    if report.passed and not report.has_hazards:
        badge = "[bold green]PASS[/bold green]"
    elif report.passed and report.has_hazards:
        badge = "[bold yellow]PASS WITH HAZARDS[/bold yellow]"
    else:
        badge = "[bold red]FAIL[/bold red]"
    con.print(
        Panel(
            f"[bold]Template:[/bold] {report.template_name}   "
            f"[bold]Status:[/bold] {badge}   "
            f"[bold]Time:[/bold] {report.duration_ms:.1f} ms",
            title="TurnFuzz Template & Prefix Audit",
            border_style="blue",
        )
    )
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Check")
    table.add_column("Result")
    table.add_column("FailureKind")
    table.add_column("Summary")
    for f in report.findings:
        res = (
            "[green]PASS[/green]"
            if f.passed
            else f"[{'yellow' if f.severity == 'warning' else 'red'}]{f.severity.upper()}[/]"
        )
        fk = f.failure_kind.value if f.failure_kind.value != "none" else "-"
        table.add_row(f.check_id, res, fk, f.summary)
    con.print(table)


def print_bench_summary(summary: BenchSummary, *, console: Console | None = None) -> None:
    con = console or Console()
    mean_sr = f"{summary.mean_shrink_ratio:.2%}" if summary.mean_shrink_ratio is not None else "n/a"
    header = (
        f"[bold]Cases:[/bold] {summary.total_cases} ({summary.bug_cases} bugs/hazards, {summary.clean_cases} clean)\n"
        f"[bold]Recall:[/bold] {summary.recall:.1%} ({summary.true_positives}/{summary.bug_cases})   "
        f"[bold]FPR:[/bold] {summary.false_positive_rate:.1%} ({summary.false_positives}/{summary.clean_cases})   "
        f"[bold]Exact FailureKind Accuracy:[/bold] {summary.exact_failure_kind_accuracy:.1%}   "
        f"[bold]Unexpected Diagnoses:[/bold] {summary.total_unexpected_diagnoses}\n"
        f"[bold]Streams:[/bold] {summary.total_streams_executed:,} ({summary.overall_streams_per_sec:,.1f} streams/s)   "
        f"[bold]Mean ddmin Shrink Ratio:[/bold] {mean_sr}   "
        f"[bold]Total Time:[/bold] {summary.total_duration_ms:.1f} ms"
    )
    con.print(Panel(header, title="TurnFuzzBench Calibration Summary", border_style="green"))

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Case ID")
    table.add_column("Category")
    table.add_column("Expected")
    table.add_column("Detected")
    table.add_column("Exact")
    table.add_column("Shrink")
    for c in summary.cases:
        exp = ", ".join(k.value for k in c.expected_failure_kinds) or "clean"
        det = ", ".join(k.value for k in c.detected_failure_kinds) or "clean"
        ok = "[green]YES[/green]" if c.exact_match else "[red]NO[/red]"
        sr = f"{c.shrink_ratio:.2%}" if c.shrink_ratio is not None else "-"
        table.add_row(c.case_id, c.category, exp, det, ok, sr)
    con.print(table)
