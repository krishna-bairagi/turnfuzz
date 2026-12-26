"""TurnFuzz CLI (``turnfuzz`` / ``tf``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from turnfuzz.bench.suite import run_benchmark
from turnfuzz.demo import run_demo
from turnfuzz.engine.fuzzer import fuzz_adapter
from turnfuzz.ir.models import ProtocolFamily
from turnfuzz.parsers.base import load_adapter
from turnfuzz.parsers.mutants import MUTANT_METADATA
from turnfuzz.report.html_report import render_html_report
from turnfuzz.report.sarif import fuzz_report_to_sarif, template_report_to_sarif
from turnfuzz.report.terminal import (
    print_bench_summary,
    print_fuzz_report,
    print_template_report,
)
from turnfuzz.templates.bpe_audit import audit_bpe_boundaries
from turnfuzz.templates.fixtures import TEMPLATE_FIXTURES, TOKENIZER_FIXTURES
from turnfuzz.templates.prefix_auditor import audit_template_full

app = typer.Typer(
    name="turnfuzz",
    help="Model-free differential fuzzer, cut-set ddmin chunk shrinker, and chat-template/prefix auditor for LLM tool-calling stacks.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


@app.command()
def demo() -> None:
    """Run a zero-config live demo catching 3 streaming parser bugs + 1 multi-turn template hazard."""
    run_demo(console=console)


@app.command()
def fuzz(
    adapter: Annotated[
        str,
        typer.Option(
            "--adapter",
            "-a",
            help="Adapter spec: 'reference:<protocol>', 'mutant:<name>', or 'module.path:factory'.",
        ),
    ],
    seed: Annotated[int, typer.Option("--seed", help="Deterministic PRNG seed.")] = 42,
    random_partitions: Annotated[
        int,
        typer.Option(
            "--random-partitions", help="Number of seeded random chunk schedules per case."
        ),
    ] = 8,
    shrink: Annotated[
        bool,
        typer.Option(
            "--shrink/--no-shrink", help="Minimize failing chunk schedules via cut-set ddmin."
        ),
    ] = True,
    byte_splits: Annotated[
        bool,
        typer.Option(
            "--byte-splits/--no-byte-splits", help="Include mid-codepoint UTF-8 byte splits."
        ),
    ] = True,
    sarif: Annotated[
        Path | None, typer.Option("--sarif", help="Write SARIF 2.1.0 JSON report to path.")
    ] = None,
    html_out: Annotated[
        Path | None,
        typer.Option("--html", help="Write zero-CDN HTML Chunk-Boundary Visualizer report."),
    ] = None,
    repro_dir: Annotated[
        Path | None,
        typer.Option("--repro-dir", help="Write zero-turnfuzz standalone Python reproducers here."),
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write structured FuzzReport JSON.")
    ] = None,
) -> None:
    """Differentially fuzz a streaming tool-call parser adapter and minimize failing chunk boundaries."""
    target = load_adapter(adapter)
    report = fuzz_adapter(
        target,
        seed=seed,
        random_partitions=random_partitions,
        include_byte_splits=byte_splits,
        shrink=shrink,
        reproducer_dir=repro_dir,
        adapter_spec=adapter,
    )
    print_fuzz_report(report, console=console)

    if sarif is not None:
        sarif.parent.mkdir(parents=True, exist_ok=True)
        sarif.write_text(json.dumps(fuzz_report_to_sarif(report), indent=2), encoding="utf-8")
        console.print(f"[cyan]Wrote SARIF 2.1.0 report:[/cyan] {sarif}")
    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        html_out.write_text(render_html_report(report), encoding="utf-8")
        console.print(f"[cyan]Wrote HTML chunk-boundary report:[/cyan] {html_out}")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[cyan]Wrote JSON report:[/cyan] {json_out}")

    if not report.passed:
        raise typer.Exit(code=1)


@app.command("audit-template")
def audit_template(
    template_path: Annotated[
        Path | None,
        typer.Argument(help="Path to a chat_template.jinja file (or omit when using --fixture)."),
    ] = None,
    fixture: Annotated[
        str | None,
        typer.Option("--fixture", "-f", help="Audit a built-in template fixture by name."),
    ] = None,
    sarif: Annotated[
        Path | None, typer.Option("--sarif", help="Write SARIF 2.1.0 JSON report.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write TemplateAuditReport JSON.")
    ] = None,
    fail_on_hazards: Annotated[
        bool,
        typer.Option(
            "--fail-on-hazards", help="Exit non-zero on warning-level prefix hazards too."
        ),
    ] = False,
) -> None:
    """Audit a Jinja2 chat template for multi-turn prefix monotonicity, minja compatibility, and closing delimiters."""
    if fixture is not None:
        if fixture not in TEMPLATE_FIXTURES:
            console.print(f"[red]Unknown template fixture {fixture!r}.[/red]")
            raise typer.Exit(code=2)
        tfix = TEMPLATE_FIXTURES[fixture]
        source = tfix.source
        name = tfix.name
    elif template_path is not None:
        if not template_path.exists():
            console.print(f"[red]Template file not found: {template_path}[/red]")
            raise typer.Exit(code=2)
        source = template_path.read_text(encoding="utf-8")
        name = template_path.name
    else:
        console.print("[red]Provide either a template file path or --fixture <name>.[/red]")
        raise typer.Exit(code=2)

    report = audit_template_full(source, template_name=name)
    print_template_report(report, console=console)

    if sarif is not None:
        sarif.parent.mkdir(parents=True, exist_ok=True)
        sarif.write_text(json.dumps(template_report_to_sarif(report), indent=2), encoding="utf-8")
        console.print(f"[cyan]Wrote SARIF 2.1.0 report:[/cyan] {sarif}")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[cyan]Wrote JSON report:[/cyan] {json_out}")

    if (not report.passed) or (fail_on_hazards and report.has_hazards):
        raise typer.Exit(code=1)


@app.command("audit-bpe")
def audit_bpe(
    fixture: Annotated[
        str,
        typer.Option("--fixture", "-f", help="Built-in tokenizer fixture to audit."),
    ] = "clean_bpe_tokenizer",
) -> None:
    """Run 3-probe BPE special-token boundary & smuggling audit on a tokenizer fixture."""
    if fixture not in TOKENIZER_FIXTURES:
        console.print(f"[red]Unknown tokenizer fixture {fixture!r}.[/red]")
        raise typer.Exit(code=2)
    bfix = TOKENIZER_FIXTURES[fixture]
    findings = audit_bpe_boundaries(
        bfix.tokenizer, list(bfix.special_tokens), template_name=bfix.name
    )
    table = Table(
        title=f"BPE Boundary Audit: {bfix.name}", show_header=True, header_style="bold cyan"
    )
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("FailureKind")
    table.add_column("Summary")
    any_fail = False
    for f in findings:
        if not f.passed:
            any_fail = True
        table.add_row(
            f.check_id,
            "[green]PASS[/green]" if f.passed else "[red]FAIL[/red]",
            f.failure_kind.value if f.failure_kind.value != "none" else "-",
            f.summary,
        )
    console.print(table)
    if any_fail:
        raise typer.Exit(code=1)


@app.command()
def bench(
    seed: Annotated[int, typer.Option("--seed", help="Deterministic PRNG seed.")] = 42,
    shrink: Annotated[
        bool,
        typer.Option(
            "--shrink/--no-shrink", help="Enable cut-set ddmin shrinking during benchmark."
        ),
    ] = True,
    json_out: Annotated[
        Path | None, typer.Option("--json-out", help="Write BenchSummary JSON.")
    ] = None,
) -> None:
    """Run the 32-case TurnFuzzBench calibration suite across parsers, templates, and BPE tokenizers."""
    summary = run_benchmark(seed=seed, shrink=shrink)
    print_bench_summary(summary, console=console)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[cyan]Wrote benchmark JSON:[/cyan] {json_out}")
    if (
        summary.false_negatives > 0
        or summary.false_positives > 0
        or summary.total_unexpected_diagnoses > 0
    ):
        raise typer.Exit(code=1)


@app.command("list")
def list_builtin() -> None:
    """List supported protocols, parser defect mutants, template fixtures, and BPE fixtures."""
    console.print("[bold]Protocol Families:[/bold] " + ", ".join(p.value for p in ProtocolFamily))
    console.print("\n[bold]Parser Mutants (use --adapter mutant:<name>):[/bold]")
    for name, meta in MUTANT_METADATA.items():
        console.print(
            f"  - [cyan]{name}[/cyan] ({meta.protocol.value}) -> {meta.expected_failure_kind.value}"
        )
    console.print("\n[bold]Template Fixtures (use --fixture <name>):[/bold]")
    for name, tf in TEMPLATE_FIXTURES.items():
        exp = ", ".join(k.value for k in tf.expected_failure_kinds) or "clean"
        console.print(f"  - [cyan]{name}[/cyan] -> {exp}")
    console.print("\n[bold]BPE Tokenizer Fixtures (use --fixture <name>):[/bold]")
    for name, bf in TOKENIZER_FIXTURES.items():
        exp = ", ".join(k.value for k in bf.expected_failure_kinds) or "clean"
        console.print(f"  - [cyan]{name}[/cyan] -> {exp}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
