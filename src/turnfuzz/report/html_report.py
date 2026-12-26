"""Zero-CDN standalone HTML Chunk-Boundary Visualizer for minimized streaming parser failures."""

from __future__ import annotations

import html

from turnfuzz.ir.models import FuzzReport


def render_html_report(report: FuzzReport) -> str:
    """Render a self-contained, zero-CDN HTML Chunk-Boundary Visualizer with strict HTML escaping."""
    status_cls = "pass" if report.passed else "fail"
    status_txt = "PASS" if report.passed else "FAIL"

    cards: list[str] = []
    for f in report.failures:
        chunk_pills: list[str] = []
        if f.shrink is not None:
            for idx, ch_txt in enumerate(f.shrink.minimized_chunks_repr):
                chunk_pills.append(
                    f'<span class="chunk"><span class="idx">#{idx}</span>'
                    f"<code>{html.escape(ch_txt)}</code></span>"
                )
            shrink_meta = (
                f"ddmin shrink: <strong>{f.shrink.original_chunk_count} &rarr; "
                f"{f.shrink.minimized_chunk_count} chunks</strong> "
                f"({f.shrink.shrink_ratio:.2%}, "
                f"{'1-minimal' if f.shrink.is_one_minimal else 'partial'}, "
                f"{f.shrink.ddmin_tests_executed} tests)"
            )
        else:
            shrink_meta = "Batch round-trip failure (no chunk splitting needed)"

        cards.append(
            f"""
            <section class="card">
              <div class="card-head">
                <span class="badge">{html.escape(f.failure_kind.value)}</span>
                <h3>{html.escape(f.case_id)}</h3>
                <span class="meta">oracle={html.escape(f.oracle)} &middot; realizable={f.tokenizer_realizable}</span>
              </div>
              <p class="summary">{html.escape(f.summary)}</p>
              <p class="shrink-meta">{shrink_meta}</p>
              <div class="chunks">{"".join(chunk_pills)}</div>
            </section>
            """
        )

    body_html = (
        "".join(cards)
        if cards
        else '<p class="empty">Zero failures detected across all streaming chunk schedules and round-trip checks.</p>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TurnFuzz Report — {html.escape(report.parser_name)}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --red:#f85149; --green:#3fb950; --cyan:#58a6ff; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:32px; background:var(--bg); color:var(--fg); font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }}
  header {{ max-width:1080px; margin:0 auto 24px; padding:20px 24px; background:var(--card); border:1px solid var(--border); border-radius:10px; }}
  h1 {{ margin:0 0 8px; font-size:22px; }}
  .stats {{ display:flex; flex-wrap:wrap; gap:18px; color:var(--muted); font-size:14px; }}
  .status.pass {{ color:var(--green); font-weight:700; }}
  .status.fail {{ color:var(--red); font-weight:700; }}
  main {{ max-width:1080px; margin:0 auto; display:grid; gap:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px 20px; }}
  .card-head {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:8px; }}
  .card-head h3 {{ margin:0; font-size:16px; }}
  .badge {{ background:rgba(248,81,73,0.16); color:var(--red); border:1px solid var(--red); border-radius:6px; padding:2px 8px; font-size:12px; font-weight:600; }}
  .meta {{ color:var(--muted); font-size:12px; margin-left:auto; }}
  .summary {{ margin:6px 0; font-size:14px; }}
  .shrink-meta {{ margin:4px 0 12px; font-size:13px; color:var(--cyan); }}
  .chunks {{ display:flex; flex-wrap:wrap; gap:8px; }}
  .chunk {{ display:inline-flex; align-items:center; gap:6px; background:#0b1320; border:1px solid #3b82f6; border-radius:6px; padding:5px 9px; font-family: ui-monospace, SFMono-Regular, monospace; font-size:12px; }}
  .chunk .idx {{ color:var(--cyan); font-weight:700; }}
  .empty {{ color:var(--green); background:var(--card); border:1px solid var(--border); border-radius:10px; padding:20px; }}
</style>
</head>
<body>
  <header>
    <h1>TurnFuzz Chunk-Boundary Report: <code>{html.escape(report.parser_name)}</code></h1>
    <div class="stats">
      <span>Protocol: <strong>{html.escape(report.protocol.value)}</strong></span>
      <span>Status: <span class="status {status_cls}">{status_txt}</span></span>
      <span>Cases: <strong>{report.cases_tested}</strong></span>
      <span>Streams: <strong>{report.streams_executed:,}</strong> ({report.streams_per_sec:,.1f}/s)</span>
      <span>Failures: <strong>{report.failures_found}</strong></span>
      <span>Duration: <strong>{report.duration_ms:.1f} ms</strong></span>
    </div>
  </header>
  <main>{body_html}</main>
</body>
</html>
"""
