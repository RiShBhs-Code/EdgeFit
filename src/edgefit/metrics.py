"""Parse llama.cpp timing output into comparable metrics."""

import re
from typing import Any

_TIMING = re.compile(
    r"(?P<kind>prompt eval|eval) time\s*=\s*(?P<ms>[\d.]+)\s*ms\s*/\s*"
    r"(?P<tokens>[\d.]+)\s*tokens\s*\(\s*(?P<rate>[\d.]+)\s*tokens per second",
    re.IGNORECASE,
)


def parse_timings(output: str) -> dict[str, Any]:
    """Return prompt/generation throughput and TTFT where llama.cpp reports it."""
    result: dict[str, Any] = {
        "prompt_tokens_per_second": None,
        "generation_tokens_per_second": None,
        "time_to_first_token_ms": None,
        "prompt_tokens": None,
        "generation_tokens": None,
    }
    for match in _TIMING.finditer(output):
        kind = match.group("kind").lower()
        prefix = "prompt" if kind == "prompt eval" else "generation"
        result[f"{prefix}_tokens_per_second"] = float(match.group("rate"))
        result[f"{prefix}_tokens"] = int(float(match.group("tokens")))
        if prefix == "prompt":
            result["time_to_first_token_ms"] = float(match.group("ms"))
    return result
