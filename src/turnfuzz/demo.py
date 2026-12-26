"""Zero-config 1-second TurnFuzz live demonstration across streaming parser & template hazards."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel

from turnfuzz.engine.fuzzer import fuzz_adapter
from turnfuzz.parsers.mutants import get_mutant_adapter
from turnfuzz.report.terminal import print_fuzz_report, print_template_report
from turnfuzz.templates.fixtures import TEMPLATE_FIXTURES
from turnfuzz.templates.prefix_auditor import audit_template_full


def run_demo(*, console: Console | None = None) -> None:
    """Showcase 3 iconic streaming bugs + 1 multi-turn template prefix hazard with cut-set ddmin shrinking."""
    con = console or Console()
    con.print(
        Panel(
            "[bold cyan]TurnFuzz Live Demo[/bold cyan] — Model-free differential fuzzer, "
            "cut-set ddmin SSE chunk shrinker, and sandboxed template/prefix auditor.",
            border_style="cyan",
        )
    )

    for mutant_name in (
        "coalesced_think_tool_drop",
        "inner_delim_infinite_loop",
        "per_chunk_utf8_replace",
    ):
        adapter = get_mutant_adapter(mutant_name)
        report = fuzz_adapter(adapter, seed=42, random_partitions=4, shrink=True)
        print_fuzz_report(report, console=con)

    tfix = TEMPLATE_FIXTURES["think_stripping_prefix_hazard"]
    treport = audit_template_full(tfix.source, template_name=tfix.name)
    print_template_report(treport, console=con)
