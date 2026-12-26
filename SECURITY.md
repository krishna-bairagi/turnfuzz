# Security Policy

## Reporting a Vulnerability

Please report security issues (such as Jinja2 sandbox escape bypasses in `turnfuzz.templates` or code-injection flaws in `turnfuzz.engine.reproducer`) privately via GitHub Security Advisories on `krishna-bairagi/turnfuzz`.

## Security Design

- All untrusted `chat_template.jinja` files are evaluated strictly inside `jinja2.sandbox.ImmutableSandboxedEnvironment`.
- Standalone reproducers serialize metadata solely as ASCII-escaped `#` comments and payloads via `repr()` / `json.dumps()`.
- HTML Chunk-Boundary Visualizer reports escape all dynamic fields via `html.escape()` and load zero external scripts or CDNs.
