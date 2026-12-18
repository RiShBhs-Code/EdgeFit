"""Run reproducible llama.cpp benchmarks through a replaceable process seam."""

import hashlib
import json
import platform
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from edgefit import __version__
from edgefit.config import BenchmarkConfig, Model
from edgefit.device import detect_device
from edgefit.evaluation import load_cases, score_exact_match, summarize_scores
from edgefit.metrics import parse_timings

ProcessRunner = Callable[..., subprocess.CompletedProcess[str]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version(binary: str, process: ProcessRunner) -> str | None:
    try:
        result = process(
            [*shlex.split(binary), "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return (result.stdout + result.stderr).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def _run_case(
    binary: str, model: Model, prompt: str, config: BenchmarkConfig, process: ProcessRunner
) -> tuple[str, dict[str, Any]]:
    command = [
        *shlex.split(binary),
        "-m",
        str(model.path),
        "-p",
        prompt,
        "-n",
        str(config.n_predict),
        "-c",
        str(config.n_ctx),
        "-ngl",
        str(config.n_gpu_layers),
        "--seed",
        str(config.seed),
        "--simple-io",
        "--no-display-prompt",
    ]
    result = process(command, capture_output=True, text=True, check=False)
    output = result.stdout or ""
    timing_text = output + "\n" + (result.stderr or "")
    if result.returncode:
        raise RuntimeError(f"llama.cpp exited {result.returncode}: {result.stderr}")
    return output.strip(), parse_timings(timing_text)


def run_benchmark(config: BenchmarkConfig, process: ProcessRunner = subprocess.run) -> list[Path]:
    """Run all configured models/cases and write one JSON result per model."""
    cases = load_cases(config.task_file)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    device = detect_device(config.device_profile)
    version = _version(config.llama_cli, process)
    saved = []
    for model in config.models:
        if not model.path.is_file():
            raise FileNotFoundError(f"Model file does not exist: {model.path}")
        predictions = []
        scores = []
        timings = []
        command = [*shlex.split(config.llama_server), "-m", str(model.path), "--host", "127.0.0.1", "--port", "8080", "-c", str(config.n_ctx), "-ngl", str(config.n_gpu_layers), "--seed", str(config.seed)]
        server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            endpoint = "http://127.0.0.1:8080"
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError("llama-server exited during startup; verify its model and GPU options")
                try:
                    urllib.request.urlopen(endpoint + "/health", timeout=1).close()
                    break
                except (OSError, urllib.error.URLError):
                    time.sleep(1)
            else:
                raise RuntimeError("Timed out waiting for llama-server to load the model")
            for index, case in enumerate(cases, 1):
                payload = json.dumps({"prompt": case["prompt"], "n_predict": config.n_predict, "seed": config.seed, "temperature": 0, "cache_prompt": False}).encode()
                request = urllib.request.Request(endpoint + "/completion", data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=600) as response:
                    data = json.loads(response.read())
                prediction = str(data.get("content", "")).strip()
                server_timing = data.get("timings") or {}
                prompt_tps = server_timing.get("prompt_per_second")
                generation_tps = server_timing.get("predicted_per_second")
                prompt_ms = server_timing.get("prompt_ms")
                timings.append({
                    "prompt_tokens_per_second": _as_float(prompt_tps),
                    "generation_tokens_per_second": _as_float(generation_tps),
                    "time_to_first_token_ms": _as_float(prompt_ms),
                })
                predictions.append({"id": case["id"], "output": prediction})
                scores.append(score_exact_match(prediction, str(case["expected"])))
                print(f"[{index}/{len(cases)}] {case['id']} complete", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        result = {
            "schema_version": 1,
            "run_id": (
                datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + f"-{model.quantization.lower()}"
            ),
            "created_at": datetime.now(UTC).isoformat(),
            "edgefit_version": __version__,
            "config": {
                "path": str(config.source),
                "seed": config.seed,
                "n_ctx": config.n_ctx,
                "n_predict": config.n_predict,
                "task_file": str(config.task_file),
            },
            "model": {
                "name": model.name,
                "quantization": model.quantization,
                "path": str(model.path),
                "sha256": sha256_file(model.path),
            },
            "llama_cpp_version": version,
            "seed": config.seed,
            "device": device,
            "metrics": {
                "prompt_tokens_per_second": _mean(t["prompt_tokens_per_second"] for t in timings),
                "generation_tokens_per_second": _mean(
                    t["generation_tokens_per_second"] for t in timings
                ),
                "time_to_first_token_ms": _mean(t["time_to_first_token_ms"] for t in timings),
                "peak_ram_bytes": None,
                "peak_vram_bytes": None,
                "memory_note": "Peak sampling is not yet implemented; values are null.",
            },
            "evaluation": summarize_scores(scores),
            "predictions": predictions,
            "case_metrics": [{"id": case["id"], **metric} for case, metric in zip(cases, timings)],
            "host": {"python": platform.python_version()},
        }
        filename = f"{result['run_id']}-{model.name}-{model.quantization}.json"
        target = config.output_dir / filename
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        saved.append(target)
    return saved


def _mean(values: Any) -> float | None:
    present = [value for value in values if value is not None]
    return round(sum(present) / len(present), 3) if present else None


def _as_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
