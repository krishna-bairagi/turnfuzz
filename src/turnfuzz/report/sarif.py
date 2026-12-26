"""SARIF 2.1.0 exporter for GitHub Code Scanning / CI integration."""

from __future__ import annotations

from typing import Any

from turnfuzz.ir.models import FuzzReport, TemplateAuditReport


def fuzz_report_to_sarif(report: FuzzReport) -> dict[str, Any]:
    """Convert a ``FuzzReport`` into a valid SARIF 2.1.0 JSON dictionary."""
    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in report.failures:
        rule_id = f"turnfuzz/{f.failure_kind.value}"
        if rule_id not in rules_map:
            rules_map[rule_id] = {
                "id": rule_id,
                "name": f.failure_kind.value,
                "shortDescription": {
                    "text": f"TurnFuzz streaming parser violation: {f.failure_kind.value}"
                },
                "defaultConfiguration": {"level": "error"},
            }
        uri = f.reproducer_path or f"parser://{report.parser_name}/{f.case_id}"
        results.append(
            {
                "ruleId": rule_id,
                "level": "error",
                "message": {"text": f"[{f.oracle}] {f.summary}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": uri},
                        }
                    }
                ],
                "properties": {
                    "case_id": f.case_id,
                    "protocol": f.protocol.value,
                    "oracle": f.oracle,
                    "tokenizer_realizable": f.tokenizer_realizable,
                    "shrink": f.shrink.model_dump() if f.shrink is not None else None,
                },
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "turnfuzz",
                        "version": "0.1.0",
                        "informationUri": "https://github.com/krishna-bairagi/turnfuzz",
                        "rules": list(rules_map.values()),
                    }
                },
                "results": results,
            }
        ],
    }


def template_report_to_sarif(report: TemplateAuditReport) -> dict[str, Any]:
    """Convert a ``TemplateAuditReport`` into a valid SARIF 2.1.0 JSON dictionary."""
    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in report.findings:
        if f.passed:
            continue
        rule_id = f"turnfuzz/{f.failure_kind.value}"
        level = "warning" if f.severity == "warning" else "error"
        if rule_id not in rules_map:
            rules_map[rule_id] = {
                "id": rule_id,
                "name": f.failure_kind.value,
                "shortDescription": {
                    "text": f"TurnFuzz template audit finding: {f.failure_kind.value}"
                },
                "defaultConfiguration": {"level": level},
            }
        results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": f.summary},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": report.template_name},
                        }
                    }
                ],
                "properties": {
                    "check_id": f.check_id,
                    "jinja_ast_nodes": f.jinja_ast_nodes,
                    "evidence": f.evidence,
                },
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "turnfuzz",
                        "version": "0.1.0",
                        "informationUri": "https://github.com/krishna-bairagi/turnfuzz",
                        "rules": list(rules_map.values()),
                    }
                },
                "results": results,
            }
        ],
    }
