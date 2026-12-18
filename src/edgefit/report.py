"""Build a markdown comparison report from saved benchmark results."""

import json
from pathlib import Path
from typing import Any


def load_results(directory: Path) -> list[dict[str, Any]]:
    results = []
    for path in sorted(directory.glob("*.json")):
        try:
            results.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read result {path}: {exc}") from exc
    if not results:
        raise ValueError(f"No JSON results found in {directory}")
    return results


def render_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# EdgeFit benchmark report",
        "",
        "| Model | Quantization | Prompt tok/s | Generation tok/s | TTFT (ms) | Exact match |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        model = result.get("model", {})
        metrics = result.get("metrics", {})
        evaluation = result.get("evaluation", {})
        score = evaluation.get("score")
        exact = f"{evaluation.get('correct', '?')}/{evaluation.get('total', '?')}" + (
            f" ({score:.1%})" if isinstance(score, (int, float)) else ""
        )
        lines.append(
            "| {name} | {quant} | {prompt} | {generation} | {ttft} | {exact} |".format(
                name=model.get("name", "unknown"),
                quant=model.get("quantization", "unknown"),
                prompt=_display(metrics.get("prompt_tokens_per_second")),
                generation=_display(metrics.get("generation_tokens_per_second")),
                ttft=_display(metrics.get("time_to_first_token_ms")),
                exact=exact,
            )
        )
    lines.extend(
        [
            "",
            "Metrics absent from a result are shown as `n/a`. "
            "Memory peak sampling is not yet implemented.",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(directory: Path) -> Path:
    report = render_report(load_results(directory))
    target = directory / "report.md"
    target.write_text(report, encoding="utf-8")
    return target


def _display(value: Any) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "n/a"
