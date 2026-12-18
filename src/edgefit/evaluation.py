"""Load task cases and score model outputs."""

import json
import re
from pathlib import Path
from typing import Any


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid task JSON on line {line_number}: {exc}") from exc
        if not all(key in item for key in ("id", "prompt", "expected")):
            raise ValueError(f"Task line {line_number} needs id, prompt, and expected")
        cases.append(item)
    if not cases:
        raise ValueError(f"Task file has no examples: {path}")
    return cases


def score_exact_match(actual: str, expected: str) -> bool:
    """Compare answers after case folding and whitespace/punctuation normalization."""

    def normalize(value: str) -> str:
        return re.sub(r"[^\w]+", " ", value.casefold()).strip()

    return normalize(actual) == normalize(expected)


def summarize_scores(scores: list[bool]) -> dict[str, Any]:
    return {
        "method": "exact_match",
        "correct": sum(scores),
        "total": len(scores),
        "score": sum(scores) / len(scores) if scores else None,
    }
