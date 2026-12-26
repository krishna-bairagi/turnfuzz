# Changelog

## v0.1.0 — Initial Release

- Lossless RFC 8259 JSON AST (`JsonValue`) preserving duplicate object keys, exact numeric lexemes, strict types, lone-surrogate rejection, and Python 3.11+ integer digit-limit handling.
- 5 spec-faithful $O(N)$ incremental byte-pushdown reference parsers and encoders (`hermes`, `qwen3_xml`, `llama3_json`, `deepseek`, `mistral`).
- Dual-oracle differential fuzzer (Round-Trip IR + Metamorphic Stream-vs-Batch) with `FORMAT_AMBIGUOUS` separation, `ResourceGuard`, and black-box causal probes for `PREMATURE_OR_MISSING_FLUSH` and `UTF8_BOUNDARY_CORRUPTION`.
- Cut-set Zeller `ddmin` streaming chunk-boundary shrinker certifying 1-minimality.
- Zero-`turnfuzz`-dependency standalone Python reproducer generator, SARIF 2.1.0 exporter, and zero-CDN HTML Chunk-Boundary Visualizer.
- Sandboxed multi-turn chat-template prefix auditor (`ImmutableSandboxedEnvironment`, deterministic `blake2b` token IDs, Jinja2 AST attribution), static `minja` dialect & turn-delimiter nesting auditor, and 3-probe BPE special-token boundary & smuggling auditor.
- 32-case `TurnFuzzBench` calibration suite (100.0% recall, 0.0% FPR, 100.0% exact `FailureKind` accuracy, 0 unexpected diagnoses).
