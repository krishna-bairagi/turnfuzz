"""Zero-turnfuzz-dependency standalone Python reproducer generator.

Security & reliability invariants:
  - Header metadata is emitted strictly as ASCII-escaped ``#`` comments (NEVER raw string
    interpolation inside triple-quoted docstrings) so arbitrary parser output can NEVER inject
    Python code or trigger ``SyntaxError``.
  - Data literals use strictly safe ``repr()`` / ``json.dumps()``.
  - Compiles generated source via ``compile(..., '<repro>', 'exec')`` before writing.
  - Has ZERO imports of ``turnfuzz`` (verifiable with ``sys.modules['turnfuzz'] = None``).
  - Normalizes JSON arguments semantically (preserving duplicate keys and strict types) so
    pretty-printed vs compact JSON never triggers false reproducer positives.
  - Uses explicit ``sys.exit(1)`` on mismatch (NEVER ``assert``, which ``python -O`` strips).
"""

from __future__ import annotations

import json
from pathlib import Path

from turnfuzz.ir.models import DifferentialFailure, ParsedTurnIR


def _safe_comment(value: object) -> str:
    collapsed = " ".join(str(value).split())[:300]
    return collapsed.encode("unicode_escape").decode("ascii")


def generate_reproducer_source(
    *,
    failure: DifferentialFailure,
    wire: bytes,
    chunks: list[bytes],
    expected: ParsedTurnIR,
    adapter_spec: str,
) -> str:
    """Generate a self-contained, zero-turnfuzz-dependency Python reproducer script."""
    expected_payload = expected.model_dump()
    header = (
        "# Standalone TurnFuzz streaming parser reproducer (ZERO turnfuzz dependency).\n"
        f"# Case:        {_safe_comment(failure.case_id)}\n"
        f"# Protocol:    {_safe_comment(failure.protocol.value)}\n"
        f"# Oracle:      {_safe_comment(failure.oracle)}\n"
        f"# FailureKind: {_safe_comment(failure.failure_kind.value)}\n"
        f"# Summary:     {_safe_comment(failure.summary)}\n\n"
    )
    body = f"""from __future__ import annotations

import importlib
import json
import sys

CASE_ID = {failure.case_id!r}
PROTOCOL = {failure.protocol.value!r}
EXPECTED_FAILURE_KIND = {failure.failure_kind.value!r}
ADAPTER_SPEC = {adapter_spec!r}
WIRE_BYTES = {wire!r}
MINIMIZED_CHUNKS = {chunks!r}
EXPECTED_TURN = json.loads({json.dumps(expected_payload, ensure_ascii=False)!r})


def _load_target(spec: str):
    if ":" not in spec:
        raise RuntimeError(f"Provide an importable 'module.path:factory' adapter spec, got: {{spec!r}}")
    mod_name, attr = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj = getattr(mod, attr)
    return obj() if callable(obj) else obj


def _canonical_json_node(raw_json: str):
    def _tag(node):
        if isinstance(node, list):
            return ["list", [_tag(x) for x in node]]
        if isinstance(node, tuple) and len(node) == 2 and node[0] == "__obj__":
            pairs = node[1]
            keys = [k for k, _ in pairs]
            has_dups = len(keys) != len(set(keys))
            tagged = [[k, _tag(v)] for k, v in pairs]
            if not has_dups:
                tagged.sort(key=lambda item: item[0])
            return ["obj", has_dups, tagged]
        return [type(node).__name__, node]

    try:
        parsed = json.loads(raw_json, object_pairs_hook=lambda pairs: ("__obj__", pairs))
        return _tag(parsed)
    except Exception:
        return ["raw", raw_json]


def _normalize_turn(turn_obj) -> dict:
    if hasattr(turn_obj, "model_dump"):
        data = turn_obj.model_dump()
    elif isinstance(turn_obj, dict):
        data = dict(turn_obj)
    else:
        raise TypeError(f"Unsupported turn result type: {{type(turn_obj).__name__}}")
    calls = []
    for tc in data.get("tool_calls", []):
        calls.append({{
            "name": tc.get("name", ""),
            "arguments": _canonical_json_node(tc.get("arguments_json", "{{}}")),
        }})
    return {{
        "reasoning": str(data.get("reasoning", "")).strip(),
        "content": str(data.get("content", "")).strip(),
        "tool_calls": calls,
    }}


def main() -> int:
    if b"".join(MINIMIZED_CHUNKS) != WIRE_BYTES:
        print("INTERNAL ERROR: MINIMIZED_CHUNKS concatenation != WIRE_BYTES", file=sys.stderr)
        return 2

    spec = sys.argv[1] if len(sys.argv) > 1 else ADAPTER_SPEC
    if spec.startswith(("reference:", "mutant:")):
        print(
            f"Reproducer bundle for {{CASE_ID}} ({{PROTOCOL}}, {{EXPECTED_FAILURE_KIND}}): "
            f"{{len(MINIMIZED_CHUNKS)}} chunks, {{len(WIRE_BYTES)}} bytes."
        )
        print("Pass an importable 'module.path:factory' CLI argument to execute against your parser.")
        return 1

    adapter = _load_target(spec)
    try:
        session = adapter.new_stream()
        for ch in MINIMIZED_CHUNKS:
            session.feed(ch)
        stream_ir = _normalize_turn(session.finalize())
    except Exception as exc:
        print(f"REPRODUCED ({{EXPECTED_FAILURE_KIND}}): parser raised {{type(exc).__name__}}: {{exc}}")
        return 1

    expected_norm = _normalize_turn(EXPECTED_TURN)
    if stream_ir != expected_norm:
        print(f"REPRODUCED ({{EXPECTED_FAILURE_KIND}}): stream output diverged from expected IR.")
        print("Expected:", json.dumps(expected_norm, ensure_ascii=False))
        print("Actual:  ", json.dumps(stream_ir, ensure_ascii=False))
        return 1

    print(f"PASS: {{CASE_ID}} matched expected IR across {{len(MINIMIZED_CHUNKS)}} chunks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
    source = header + body
    compile(source, "<turnfuzz_reproducer>", "exec")
    return source


def write_reproducer(
    output_dir: Path,
    *,
    failure: DifferentialFailure,
    wire: bytes,
    chunks: list[bytes],
    expected: ParsedTurnIR,
    adapter_spec: str,
) -> Path:
    """Write a verified zero-turnfuzz-dependency reproducer file with collision-free filename."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_proto = "".join(c if (c.isalnum() or c in "_-") else "_" for c in failure.protocol.value)
    safe_case = "".join(c if (c.isalnum() or c in "_-") else "_" for c in failure.case_id)
    safe_kind = "".join(
        c if (c.isalnum() or c in "_-") else "_" for c in failure.failure_kind.value
    )
    base_name = f"repro_{safe_proto}_{safe_case}_{safe_kind}"
    out_path = output_dir / f"{base_name}.py"
    suffix = 1
    while out_path.exists():
        out_path = output_dir / f"{base_name}_{suffix}.py"
        suffix += 1
    source = generate_reproducer_source(
        failure=failure,
        wire=wire,
        chunks=chunks,
        expected=expected,
        adapter_spec=adapter_spec,
    )
    out_path.write_text(source, encoding="utf-8")
    return out_path
