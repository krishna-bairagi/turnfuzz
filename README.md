# TurnFuzz

**Model-free differential fuzzer, cut-set `ddmin` SSE chunk shrinker, and sandboxed chat-template/prefix auditor for LLM tool-calling & serving stacks.**

[![CI](https://github.com/krishna-bairagi/turnfuzz/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/turnfuzz/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

---

## Why TurnFuzz?

Open-model tool-calling bugs in serving engines (`vLLM`, `SGLang`, `llama.cpp`, `TGI`, OpenAI-compatible proxies, and agent SDKs) are notoriously hard to catch with batch unit tests because they depend on **exact streaming chunk boundaries**, **type-lossy JSON parsing**, and **multi-turn chat-template drift**:

- `</think><tool_call>` arriving coalesced in a single SSE delta silently drops the tool call.
- A quoted `"</tool_call>"` inside a JSON argument string truncates the call (or triggers an infinite non-progress loop) in **both** batch and streaming modes — defeating naive `stream == batch` tests.
- Leading-zero strings like `"00123"` or `"true"` are silently coerced into `123` or `true`.
- Per-chunk `chunk.decode("utf-8", errors="replace")` corrupts 3/4-byte UTF-8 emojis and DeepSeek fullwidth control markers (`<｜tool▁call▁begin｜>`) into `U+FFFD`.
- Multi-turn `chat_template.jinja` files retroactively strip historical `<think>` blocks, breaking KV-cache prefix reuse and causing RL/training token-ID mismatch.
- Missing special-token registrations fragment `<tool_call>` across subwords, fuse it with `\n`, or allow untrusted user text to smuggle privileged control tokens.

**TurnFuzz** finds these failures deterministically **without running any LLM weights or GPU**, shrinks failing chunk splits via **cut-set Zeller `ddmin`** down to a **1-minimal** witness (typically 1–2 chunks), and emits **zero-`turnfuzz`-dependency standalone Python reproducers**, **SARIF 2.1.0**, and **zero-CDN HTML Chunk-Boundary Visualizers**.

---

## Key Capabilities

1. **Dual Independent Oracles (Defeats Common-Mode Bugs)**
   - **Round-Trip IR Oracle:** `ParseBatch(Encode(ExpectedIR)) == ExpectedIR` and `Finalize(StreamParse(Partition(Encode(ExpectedIR)))) == ExpectedIR`
   - **Metamorphic Partition Invariance Oracle:** `Finalize(StreamParse(Partition(B))) == ParseBatch(B)`
   - **Explicit `FORMAT_AMBIGUOUS` Separation:** Distinguishes genuinely unrepresentable wire payloads (e.g., literal `</parameter>` inside unescaped Qwen3 XML) from parser bugs.
   - **Lossless RFC 8259 JSON AST (`JsonValue`):** Preserves duplicate object keys, exact numeric lexemes, strict `bool` vs `int` vs `float` vs `str` distinctions, and rejects lone UTF-16 surrogates and oversized integer digit bombs cleanly.

2. **5 Built-In Spec-Faithful $O(N)$ Reference Protocols**
   - `hermes` (`<think>...</think>` + `<tool_call>...</tool_call>`)
   - `qwen3_xml` (`<function=NAME><parameter=K>V</parameter></function>`)
   - `llama3_json` (`<|python_tag|>...<|eom_id|>`)
   - `deepseek` (fullwidth Unicode `<｜tool▁calls▁begin｜>...`)
   - `mistral` (`[TOOL_CALLS][...]`)

3. **Cut-Set Zeller `ddmin` Chunk-Boundary Shrinker**
   - Parameterized over byte cut indices $C \subseteq \{1, \dots, L-1\}$ so removing cuts *merges* adjacent chunks while strictly preserving `b"".join(chunks) == wire` bit-for-bit.
   - Locks the exact `FailureKind` and oracle during shrinking, verifies initial failure preconditions, and certifies true **1-minimality**.

4. **Sandboxed Multi-Turn Template Prefix Auditor, Jinja AST Dialect Auditor & 3-Probe BPE Auditor**
   - Renders untrusted `chat_template.jinja` strictly inside `jinja2.sandbox.ImmutableSandboxedEnvironment` with `jinja2.ext.loopcontrols`, HF-compatible `tojson(indent=..., ensure_ascii=...)`, `raise_exception`, and `strftime_now`.
   - Deterministic `blake2b` fallback token-ID encoding (100% invariant across `PYTHONHASHSEED`), separating benign `<= 1`-token trailing boundary healing from interior prefix mutations (`PREFIX_MONOTONICITY_HAZARD`) with Jinja AST node attribution.
   - Static Jinja2 AST compatibility checks (allowing valid `namespace(...)` while flagging unsupported `minja` methods like `.splitlines()`, composition tags like `{% include %}`, and unbalanced/inverted turn delimiters like `<|im_end|><|im_start|>`).
   - 3-probe BPE boundary audit: **Special-Token Fragmentation**, **Adjacent-Character Boundary Fusion**, and **Untrusted User-Input Role/Control-Token Smuggling**.

---

## Quick Start

```bash
pip install turnfuzz
```

Or with `uv`:

```bash
uv tool run turnfuzz demo
```

### 1. Run the 1-second zero-config live demo

```bash
turnfuzz demo
```

### 2. Fuzz your own streaming parser adapter

Implement the tiny `StreamingParserAdapter` protocol (`name`, `protocol`, `parse_batch(bytes) -> ParsedTurnIR`, `new_stream() -> StreamSession`) and run:

```bash
turnfuzz fuzz \
  --adapter my_pkg.parsers:make_adapter \
  --repro-dir ./reproducers \
  --sarif ./turnfuzz.sarif \
  --html ./turnfuzz_report.html
```

Or test against any of the 5 clean reference parsers or 14 built-in parser defect mutants:

```bash
turnfuzz fuzz --adapter reference:hermes
turnfuzz fuzz --adapter mutant:coalesced_think_tool_drop --html report.html --repro-dir ./repros
turnfuzz list
```

### 3. Audit a `chat_template.jinja` or BPE tokenizer

```bash
turnfuzz audit-template path/to/chat_template.jinja --sarif template.sarif
turnfuzz audit-template --fixture think_stripping_prefix_hazard
turnfuzz audit-bpe --fixture user_role_smuggling
```

### 4. Reproduce `TurnFuzzBench` (32 calibrated cases)

```bash
turnfuzz bench
```

---

## Measured `TurnFuzzBench` Results

Measured via `uv run turnfuzz bench` on Python 3.12.13 (macOS arm64, CPU-only, seed=42):

| Metric | Measured Result |
| :--- | :---: |
| **Total Calibrated Cases** | **32** (22 bugs/hazards + 10 clean controls) |
| **Recall** | **100.0%** (22 / 22) |
| **False Positive Rate (FPR)** | **0.0%** (0 / 10) |
| **Exact `FailureKind` Set Accuracy** | **100.0%** (22 / 22) |
| **Unexpected Diagnoses** | **0** |
| **Throughput** | **6,652.2 streams/sec** (`4,964` streams in `746.2 ms`) |
| **Worst-Case 1-Byte Stream `ddmin` Shrink** | **120+ chunks → 2 chunks** (`<3%` shrink ratio, verified 1-minimal) |

### Coverage Matrix (32 Cases)

- **14 Parser Defect Mutants (across Hermes, Qwen3 XML, Llama 3 JSON, DeepSeek, Mistral):**
  `coalesced_think_tool_drop`, `naive_inner_delim_truncate` (common-mode batch+stream bug), `inner_delim_infinite_loop`, `parallel_second_call_drop`, `string_to_int_coercion`, `string_to_bool_coercion`, `missing_eof_flush`, `per_chunk_utf8_replace`, `duplicate_key_silent_drop`, `preamble_content_leak`, `duplicated_call_on_split`, `reasoning_truncation_bug`, `parser_crash_on_split_escape`, `tool_name_corruption`.
- **5 Clean Spec-Faithful Reference Parsers:** `hermes`, `qwen3_xml`, `llama3_json`, `deepseek`, `mistral`.
- **8 Chat Template Cases (5 defective/hazard + 3 clean controls):** historical `<think>` stripping (`PREFIX_MONOTONICITY_HAZARD`), missing `<turn|>` closer (`TEMPLATE_MISSING_TURN_CLOSER`), `{% include %}` & `.splitlines()` (`TEMPLATE_MINJA_INCOMPATIBLE`), SSTI sandbox escape (`TEMPLATE_SANDBOX_VIOLATION`), plus 3 clean Hermes/Gemma/Llama3 templates using valid `namespace(...)`.
- **5 BPE Boundary Cases (3 defective + 2 clean controls):** fragmented `<tool_call>`, `\n` boundary fusion, untrusted user role smuggling, plus 2 clean tokenizers (standard + DeepSeek Unicode).

---

## Architecture

See [docs/DESIGN.md](docs/DESIGN.md) for the full design specification covering:
- Lossless `JsonValue` AST & strict type/duplicate-key comparison
- Incremental $O(N)$ byte-pushdown streaming parsers
- Cut-set Zeller `ddmin` shrinker & 1-minimality proof
- Black-box causal probes for `PREMATURE_OR_MISSING_FLUSH` and `UTF8_BOUNDARY_CORRUPTION`
- Sandboxed multi-turn template & BPE auditing

---

## Development

```bash
uv sync --extra dev
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run turnfuzz bench
```

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
