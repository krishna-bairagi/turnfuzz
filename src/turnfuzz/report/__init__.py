"""Terminal Rich, SARIF 2.1.0, and zero-CDN standalone HTML Chunk-Boundary Visualizer reporters."""

from turnfuzz.report.html_report import render_html_report
from turnfuzz.report.sarif import fuzz_report_to_sarif, template_report_to_sarif
from turnfuzz.report.terminal import print_bench_summary, print_fuzz_report, print_template_report

__all__ = [
    "fuzz_report_to_sarif",
    "print_bench_summary",
    "print_fuzz_report",
    "print_template_report",
    "render_html_report",
    "template_report_to_sarif",
]
