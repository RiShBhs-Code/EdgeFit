import hashlib
import json
import subprocess
from pathlib import Path

from edgefit.config import BenchmarkConfig, Model
from edgefit.runner import run_benchmark


def test_benchmark_uses_mocked_llama_process_and_records_reproducibility(tmp_path: Path):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"model fixture")
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text('{"id":"one","prompt":"say yes","expected":"yes"}\n', encoding="utf-8")
    output = tmp_path / "results"
    config = BenchmarkConfig(
        tmp_path / "config.yaml",
        (Model("tiny", "Q4_K_M", model_path),),
        tasks,
        output,
        "llama-cli",
        7,
        512,
        10,
        {},
    )
    calls = []

    def fake_process(command, **kwargs):
        calls.append(command)
        if "--version" in command:
            return subprocess.CompletedProcess(command, 0, "llama.cpp test-version", "")
        return subprocess.CompletedProcess(
            command,
            0,
            "yes\n",
            "prompt eval time = 10.0 ms / 2 tokens ( 200.0 tokens per second)\n"
            "eval time = 20.0 ms / 4 tokens ( 200.0 tokens per second)",
        )

    paths = run_benchmark(config, process=fake_process)
    result = json.loads(paths[0].read_text(encoding="utf-8"))
    assert len(calls) == 2
    assert result["model"]["sha256"] == hashlib.sha256(b"model fixture").hexdigest()
    assert result["llama_cpp_version"] == "llama.cpp test-version"
    assert result["seed"] == 7
    assert result["evaluation"]["score"] == 1.0
    assert result["metrics"]["peak_vram_bytes"] is None
