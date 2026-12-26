"""Static Jinja2 AST dialect compatibility & structural turn-delimiter balance auditor.

Carefully calibrated against real Jinja2 / ``minja`` (llama.cpp) serving engines:
  - **VALID** ``namespace(...)`` is explicitly ALLOWED (never falsely flagged!).
  - **REAL incompatibilities** flagged as ``TEMPLATE_MINJA_INCOMPATIBLE``:
      * Unsupported Python methods absent from ``minja`` (e.g., ``.splitlines()``,
        ``.zfill()``, ``.format()``, ``.encode()``, ``.decode()``, ``.center()``)
      * Unsupported Jinja2 composition tags (``{% import %}``, ``{% include %}``, ``{% extends %}``)
  - **Missing or misordered closing turn delimiters** flagged as ``TEMPLATE_MISSING_TURN_CLOSER``:
      * Walks opening/closing delimiter occurrences sequentially (checking both order and
        nesting depth, catching inverted ``<|im_end|><|im_start|>`` as well as missing closers!).
"""

from __future__ import annotations

import copy
import datetime
import json
from typing import Any

from jinja2 import Environment, nodes
from jinja2.exceptions import SecurityError, TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from turnfuzz.ir.models import FailureKind, TemplateAuditFinding

_UNSUPPORTED_MINJA_METHODS = frozenset(
    {
        "splitlines",
        "zfill",
        "center",
        "ljust",
        "rjust",
        "format",
        "format_map",
        "encode",
        "decode",
        "expandtabs",
        "maketrans",
        "translate",
        "partition",
        "rpartition",
        "swapcase",
        "casefold",
    }
)

_TURN_DELIMITER_PAIRS: tuple[tuple[str, str], ...] = (
    ("<|im_start|>", "<|im_end|>"),
    ("<start_of_turn>", "<end_of_turn>"),
    ("<|turn>", "<turn|>"),
    ("<|start_header_id|>", "<|eot_id|>"),
)


def _tojson_filter(
    value: Any,
    indent: int | None = None,
    ensure_ascii: bool = False,
    separators: tuple[str, str] | None = None,
    sort_keys: bool = False,
) -> str:
    return json.dumps(
        value,
        indent=indent,
        ensure_ascii=ensure_ascii,
        separators=separators,
        sort_keys=sort_keys,
    )


def _sample_messages_for_closer_check() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Ping"},
        {"role": "assistant", "content": "Pong"},
        {"role": "user", "content": "Thanks"},
    ]


def _check_delimiter_nesting(rendered: str, open_m: str, close_m: str) -> str | None:
    """Verify strict sequential 0/1 nesting of ``open_m`` ... ``close_m`` in ``rendered``."""
    pos = 0
    depth = 0
    opens = 0
    closes = 0
    while True:
        io = rendered.find(open_m, pos)
        ic = rendered.find(close_m, pos)
        if io == -1 and ic == -1:
            break
        if io != -1 and (ic == -1 or io < ic):
            opens += 1
            depth += 1
            if depth > 1:
                return f"Nested/unclosed {open_m!r} before matching {close_m!r} (at offset {io})."
            pos = io + len(open_m)
        else:
            closes += 1
            depth -= 1
            if depth < 0:
                return f"Unexpected {close_m!r} before matching {open_m!r} (at offset {ic})."
            pos = ic + len(close_m)
    if opens > 0 and depth != 0:
        return f"Opened {opens} turn(s) with {open_m!r} but emitted only {closes} closing {close_m!r} marker(s)."
    return None


def audit_template_dialect(
    template_source: str,
    *,
    template_name: str = "chat_template.jinja",
    messages: list[dict[str, Any]] | None = None,
) -> list[TemplateAuditFinding]:
    """Run Jinja2 AST dialect checks (minja compatibility + sequential turn-delimiter balance check)."""
    findings: list[TemplateAuditFinding] = []
    env = Environment(autoescape=False, extensions=["jinja2.ext.loopcontrols"])
    try:
        ast = env.parse(template_source)
    except TemplateError as exc:
        return [
            TemplateAuditFinding(
                check_id="jinja_ast_parse",
                passed=False,
                severity="critical",
                failure_kind=FailureKind.TEMPLATE_MINJA_INCOMPATIBLE,
                summary=f"Template '{template_name}' has invalid Jinja2 syntax: {exc}",
                evidence=[str(exc)],
            )
        ]

    # 1. Static AST audit for genuine minja/dialect incompatibilities (allowing valid namespace!)
    incompat_evidence: list[str] = []
    incompat_nodes: list[str] = []

    for call in ast.find_all(nodes.Call):
        lineno = getattr(call, "lineno", "?")
        if isinstance(call.node, nodes.Getattr) and call.node.attr in _UNSUPPORTED_MINJA_METHODS:
            incompat_evidence.append(
                f"Line {lineno}: method '.{call.node.attr}()' is not supported by minja / llama.cpp Jinja runtimes."
            )
            incompat_nodes.append(f"Getattr(.{call.node.attr}, line={lineno})")

    for node_cls, label in (
        (nodes.Include, "include"),
        (nodes.Import, "import"),
        (nodes.FromImport, "from-import"),
        (nodes.Extends, "extends"),
    ):
        for n in ast.find_all(node_cls):
            lineno = getattr(n, "lineno", "?")
            incompat_evidence.append(
                f"Line {lineno}: '{{% {label} ... %}}' is unsupported in standalone chat templates."
            )
            incompat_nodes.append(f"{node_cls.__name__}(line={lineno})")

    if incompat_evidence:
        findings.append(
            TemplateAuditFinding(
                check_id="jinja_dialect_minja",
                passed=False,
                severity="high",
                failure_kind=FailureKind.TEMPLATE_MINJA_INCOMPATIBLE,
                summary=f"Template '{template_name}' uses {len(incompat_evidence)} Jinja2/minja-incompatible construct(s).",
                jinja_ast_nodes=incompat_nodes,
                evidence=incompat_evidence,
            )
        )
    else:
        findings.append(
            TemplateAuditFinding(
                check_id="jinja_dialect_minja",
                passed=True,
                severity="info",
                failure_kind=FailureKind.NONE,
                summary=f"Template '{template_name}' passed static Jinja2/minja AST dialect compatibility checks.",
            )
        )

    # 2. Structural closing turn-delimiter sequential balance check on rendered output
    sb_env = ImmutableSandboxedEnvironment(
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"],
    )
    sb_env.filters["tojson"] = _tojson_filter
    sb_env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(TemplateError(msg))
    sb_env.globals["strftime_now"] = lambda fmt: datetime.datetime(
        2026, 1, 1, 0, 0, 0, tzinfo=datetime.UTC
    ).strftime(fmt)

    closer_evidence: list[str] = []
    render_err_kind: FailureKind | None = None
    render_err_msg = ""
    try:
        tmpl = sb_env.from_string(template_source)
        sample_msgs = copy.deepcopy(
            messages if messages is not None else _sample_messages_for_closer_check()
        )
        rendered = tmpl.render(
            messages=sample_msgs,
            add_generation_prompt=False,
            bos_token="",
            eos_token="",
        )
        for open_m, close_m in _TURN_DELIMITER_PAIRS:
            err = _check_delimiter_nesting(rendered, open_m, close_m)
            if err is not None:
                closer_evidence.append(err)
    except SecurityError as exc:
        render_err_kind = FailureKind.TEMPLATE_SANDBOX_VIOLATION
        render_err_msg = f"Sandbox blocked template during delimiter check: {exc}"
    except Exception as exc:
        render_err_kind = FailureKind.TEMPLATE_MINJA_INCOMPATIBLE
        render_err_msg = (
            f"Template failed to render during delimiter check: {type(exc).__name__}: {exc}"
        )

    if render_err_kind is not None:
        findings.append(
            TemplateAuditFinding(
                check_id="turn_delimiter_balance",
                passed=False,
                severity="critical"
                if render_err_kind == FailureKind.TEMPLATE_SANDBOX_VIOLATION
                else "high",
                failure_kind=render_err_kind,
                summary=render_err_msg,
                evidence=[render_err_msg],
            )
        )
    elif closer_evidence:
        findings.append(
            TemplateAuditFinding(
                check_id="turn_delimiter_balance",
                passed=False,
                severity="critical",
                failure_kind=FailureKind.TEMPLATE_MISSING_TURN_CLOSER,
                summary=f"Template '{template_name}' has unbalanced or misordered turn delimiter(s).",
                evidence=closer_evidence,
            )
        )
    else:
        findings.append(
            TemplateAuditFinding(
                check_id="turn_delimiter_balance",
                passed=True,
                severity="info",
                failure_kind=FailureKind.NONE,
                summary=f"Template '{template_name}' balances all opening and closing turn delimiters in valid order.",
            )
        )

    return findings
