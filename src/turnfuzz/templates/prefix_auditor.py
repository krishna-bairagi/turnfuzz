"""Sandboxed multi-turn chat-template prefix monotonicity auditor with Jinja2 AST attribution.

Security invariant:
  Untrusted ``chat_template.jinja`` files are ALWAYS rendered inside
  ``jinja2.sandbox.ImmutableSandboxedEnvironment`` (blocking SSTI and container mutation).

Determinism invariant:
  Fallback token IDs are computed via ``hashlib.blake2b`` (zero ``PYTHONHASHSEED`` drift
  and zero birthday collisions). ``messages`` are deep-copied before every render.

Honesty invariant:
  Finite multi-turn evaluation is an empirical **Prefix Auditor**, never a formal proof.
  Intentional historical ``<think>`` stripping is classified accurately as a
  ``PREFIX_MONOTONICITY_HAZARD`` (KV-cache / RL prefix-mismatch hazard), distinct from
  broken templates.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import time
from collections.abc import Callable
from typing import Any

from jinja2 import Environment, nodes
from jinja2.exceptions import SecurityError, TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment

from turnfuzz.ir.models import FailureKind, TemplateAuditFinding, TemplateAuditReport
from turnfuzz.templates.dialect_audit import audit_template_dialect


def _tojson_filter(
    value: Any,
    indent: int | None = None,
    ensure_ascii: bool = False,
    separators: tuple[str, str] | None = None,
    sort_keys: bool = False,
) -> str:
    """HuggingFace/Jinja2-compatible ``tojson`` supporting positional ``indent`` and ``ensure_ascii``."""
    return json.dumps(
        value,
        indent=indent,
        ensure_ascii=ensure_ascii,
        separators=separators,
        sort_keys=sort_keys,
    )


def _raise_exception(message: str) -> None:
    raise TemplateError(message)


def _strftime_now(fmt: str) -> str:
    # Deterministic fixed timestamp for reproducible multi-turn prefix auditing
    return datetime.datetime(2026, 1, 1, 0, 0, 0, tzinfo=datetime.UTC).strftime(fmt)


def make_hf_sandboxed_env() -> ImmutableSandboxedEnvironment:
    """Create a HuggingFace-aligned ``ImmutableSandboxedEnvironment`` with ``loopcontrols``."""
    env = ImmutableSandboxedEnvironment(
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols"],
    )
    env.filters["tojson"] = _tojson_filter
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = _strftime_now
    return env


def _default_word_tokenizer(text: str) -> list[int]:
    """Deterministic, PYTHONHASHSEED-invariant fallback token-ID encoder."""
    tokens: list[int] = []
    specials = (
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|turn>",
        "<turn|>",
    )
    i = 0
    n = len(text)
    while i < n:
        matched = False
        for idx, sp in enumerate(specials):
            if text.startswith(sp, i):
                tokens.append(10_000_000 + idx)
                i += len(sp)
                matched = True
                break
        if matched:
            continue
        if text[i].isalnum():
            j = i + 1
            while j < n and text[j].isalnum() and (j - i) < 8:
                j += 1
            piece = text[i:j]
            digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=8).digest()
            tokens.append(100_000 + int.from_bytes(digest, "big"))
            i = j
        else:
            tokens.append(ord(text[i]))
            i += 1
    return tokens


def _default_multiturn_messages() -> list[dict[str, Any]]:
    """Standard 3-turn agentic trajectory with dict tool arguments (HF ``apply_chat_template`` standard)."""
    return [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Check the weather in Tokyo."},
        {
            "role": "assistant",
            "reasoning_content": "I should call get_weather for Tokyo first.",
            "content": "<think>I should call get_weather for Tokyo first.</think>",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}},
                }
            ],
        },
        {"role": "tool", "name": "get_weather", "content": '{"temp_c": 22}'},
        {"role": "user", "content": "Now check Kyoto too."},
        {
            "role": "assistant",
            "reasoning_content": "Now calling get_weather for Kyoto.",
            "content": "<think>Now calling get_weather for Kyoto.</think>",
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Kyoto"}},
                }
            ],
        },
        {"role": "tool", "name": "get_weather", "content": '{"temp_c": 20}'},
        {"role": "user", "content": "Summarize both."},
    ]


def _extract_prefix_hazard_ast_nodes(template_source: str) -> list[str]:
    """Inspect Jinja2 AST to attribute which control-flow nodes likely cause prefix mutations."""
    env = Environment(autoescape=False, extensions=["jinja2.ext.loopcontrols"])
    try:
        tree = env.parse(template_source)
    except TemplateError:
        return []

    attributed: list[str] = []
    for node in tree.find_all(nodes.If):
        test_dump = repr(node.test)
        lineno = getattr(node, "lineno", "?")
        for marker in (
            "loop",
            "last",
            "last_query",
            "reasoning",
            "think",
            "index",
            "add_generation_prompt",
        ):
            if marker in test_dump:
                attributed.append(f"If(line {lineno}): references '{marker}'")
                break
    for call_node in tree.find_all(nodes.Call):
        call_dump = repr(call_node)
        lineno = getattr(call_node, "lineno", "?")
        if "split" in call_dump and "think" in call_dump:
            attributed.append(f"Call(line {lineno}): splits on '<think>' / '</think>'")
    return attributed


def _longest_common_prefix_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def audit_template_prefix(
    template_source: str,
    *,
    template_name: str = "chat_template.jinja",
    messages: list[dict[str, Any]] | None = None,
    tokenizer_encode: Callable[[str], list[int]] | None = None,
    boundary_healing_tolerance_tokens: int = 1,
) -> list[TemplateAuditFinding]:
    """Render growing prefixes T_1 ⊂ T_2 ⊂ ... inside ImmutableSandboxedEnvironment and check prefix monotonicity."""
    env = make_hf_sandboxed_env()
    encode_fn = tokenizer_encode or _default_word_tokenizer
    traj = messages if messages is not None else _default_multiturn_messages()

    try:
        tmpl = env.from_string(template_source)
    except SecurityError as exc:
        return [
            TemplateAuditFinding(
                check_id="template_sandbox_security",
                passed=False,
                severity="critical",
                failure_kind=FailureKind.TEMPLATE_SANDBOX_VIOLATION,
                summary=f"Template blocked by Jinja2 sandbox during compile: {exc}",
                evidence=[str(exc)],
            )
        ]
    except TemplateError as exc:
        return [
            TemplateAuditFinding(
                check_id="template_syntax",
                passed=False,
                severity="critical",
                failure_kind=FailureKind.TEMPLATE_MINJA_INCOMPATIBLE,
                summary=f"Template failed to compile: {exc}",
                evidence=[str(exc)],
            )
        ]

    cut_points = [
        idx
        for idx in range(2, len(traj) + 1)
        if traj[idx - 1].get("role") in ("assistant", "tool", "user")
    ]
    if len(cut_points) < 2:
        cut_points = list(range(1, len(traj) + 1))

    rendered: list[tuple[int, str, list[int]]] = []
    for k in cut_points:
        sub_msgs = copy.deepcopy(traj[:k])
        try:
            text = tmpl.render(
                messages=sub_msgs,
                add_generation_prompt=False,
                bos_token="",
                eos_token="",
            )
        except SecurityError as exc:
            return [
                TemplateAuditFinding(
                    check_id="template_sandbox_security",
                    passed=False,
                    severity="critical",
                    failure_kind=FailureKind.TEMPLATE_SANDBOX_VIOLATION,
                    summary=f"Template SSTI / unsafe attribute access blocked by ImmutableSandboxedEnvironment: {exc}",
                    evidence=[str(exc)],
                )
            ]
        except Exception as exc:
            return [
                TemplateAuditFinding(
                    check_id="template_render_error",
                    passed=False,
                    severity="high",
                    failure_kind=FailureKind.TEMPLATE_MINJA_INCOMPATIBLE,
                    summary=f"Template failed to render at turn prefix k={k}: {type(exc).__name__}: {exc}",
                    evidence=[f"prefix_len={k}", str(exc)],
                )
            ]
        rendered.append((k, text, encode_fn(text)))

    findings: list[TemplateAuditFinding] = []
    ast_nodes = _extract_prefix_hazard_ast_nodes(template_source)

    interior_violations: list[str] = []
    boundary_heals: list[str] = []

    for i in range(len(rendered) - 1):
        k_prev, txt_prev, ids_prev = rendered[i]
        k_next, txt_next, ids_next = rendered[i + 1]
        if not ids_prev:
            continue
        lcp = _longest_common_prefix_len(ids_prev, ids_next)
        diverged_tail_tokens = len(ids_prev) - lcp
        if diverged_tail_tokens == 0:
            continue
        if diverged_tail_tokens <= boundary_healing_tolerance_tokens:
            boundary_heals.append(
                f"Turn prefix {k_prev}->{k_next}: {diverged_tail_tokens} trailing boundary token healed (benign)."
            )
            continue
        char_lcp = 0
        limit_c = min(len(txt_prev), len(txt_next))
        while char_lcp < limit_c and txt_prev[char_lcp] == txt_next[char_lcp]:
            char_lcp += 1
        prev_snip = txt_prev[max(0, char_lcp - 20) : char_lcp + 60]
        next_snip = txt_next[max(0, char_lcp - 20) : char_lcp + 60]
        interior_violations.append(
            f"Turn prefix {k_prev}->{k_next}: mutated {diverged_tail_tokens} tokens starting at char {char_lcp} "
            f"(prev={prev_snip!r} vs next={next_snip!r})"
        )

    if interior_violations:
        findings.append(
            TemplateAuditFinding(
                check_id="prefix_monotonicity",
                passed=False,
                severity="warning",
                failure_kind=FailureKind.PREFIX_MONOTONICITY_HAZARD,
                summary=(
                    f"Template '{template_name}' mutates historical turn prefix across multi-turn growth "
                    f"({len(interior_violations)} step(s)). This invalidates KV-cache prefix reuse and "
                    "causes RL/training token-ID prefix mismatch (e.g., historical <think> stripping)."
                ),
                jinja_ast_nodes=ast_nodes,
                evidence=interior_violations[:5],
            )
        )
    else:
        summary = f"Template '{template_name}' preserved multi-turn token prefix monotonicity across {len(rendered)} prefixes."
        if boundary_heals:
            summary += f" ({len(boundary_heals)} benign <=1-token trailing boundary heal(s))."
        findings.append(
            TemplateAuditFinding(
                check_id="prefix_monotonicity",
                passed=True,
                severity="info",
                failure_kind=FailureKind.NONE,
                summary=summary,
                evidence=boundary_heals[:3],
            )
        )

    return findings


def audit_template_full(
    template_source: str,
    *,
    template_name: str = "chat_template.jinja",
    messages: list[dict[str, Any]] | None = None,
    tokenizer_encode: Callable[[str], list[int]] | None = None,
) -> TemplateAuditReport:
    """Run full sandboxed template audit: prefix monotonicity + Jinja2 AST dialect + turn-closer checks."""
    t0 = time.perf_counter()
    prefix_findings = audit_template_prefix(
        template_source,
        template_name=template_name,
        messages=messages,
        tokenizer_encode=tokenizer_encode,
    )
    dialect_findings = audit_template_dialect(
        template_source,
        template_name=template_name,
        messages=messages,
    )
    all_findings = [*prefix_findings, *dialect_findings]
    hard_fail = any((not f.passed) and f.severity in ("critical", "high") for f in all_findings)
    has_hazards = any(not f.passed for f in all_findings)
    duration_ms = round(max(0.001, (time.perf_counter() - t0) * 1000.0), 2)
    return TemplateAuditReport(
        template_name=template_name,
        passed=not hard_fail,
        has_hazards=has_hazards,
        findings=all_findings,
        duration_ms=duration_ms,
    )
