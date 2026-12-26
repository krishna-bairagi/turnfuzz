# Contributing to TurnFuzz

Contributions are welcome — especially new open-model protocol families, serving-engine parser adapters, and real-world streaming/template regression fixtures.

## Local Setup

```bash
uv sync --extra dev
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run turnfuzz bench
```

## Guidelines

- Keep `src/turnfuzz/` strictly typed (`mypy --strict`) with zero runtime dependency on `pytest`.
- Every new parser defect class or template hazard should include both a minimal reproduction unit test and a calibrated `TurnFuzzBench` case.
- Never interpolate untrusted payloads raw into generated Python scripts or HTML output.
