from pathlib import Path

import pytest

from edgefit.config import load_config


def test_load_config_resolves_paths_from_config(tmp_path: Path):
    config = tmp_path / "bench.yaml"
    config.write_text(
        """task_file: tasks.jsonl
models:
  - name: tiny
    quantization: Q4_K_M
    path: tiny.gguf
""",
        encoding="utf-8",
    )
    loaded = load_config(config)
    assert loaded.task_file == (tmp_path / "tasks.jsonl").resolve()
    assert loaded.models[0].path == (tmp_path / "tiny.gguf").resolve()
    assert loaded.seed == 42


def test_rejects_unsupported_quantization(tmp_path: Path):
    config = tmp_path / "bench.yaml"
    config.write_text(
        """models:
  - name: tiny
    quantization: Q2_K
    path: tiny.gguf
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported quantization"):
        load_config(config)
