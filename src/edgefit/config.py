"""Loading and validating EdgeFit benchmark configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Model:
    name: str
    quantization: str
    path: Path


@dataclass(frozen=True)
class BenchmarkConfig:
    source: Path
    models: tuple[Model, ...]
    task_file: Path
    output_dir: Path
    llama_cli: str
    seed: int
    n_ctx: int
    n_predict: int
    device_profile: dict[str, Any]
    n_gpu_layers: int = 0
    llama_server: str = "llama-server"


def load_config(path: str | Path) -> BenchmarkConfig:
    """Load a YAML config; resolve file paths relative to that config."""
    source = Path(path).expanduser().resolve()
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Cannot read config {source}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Config must be a YAML mapping")
    base = source.parent
    env_file = base.parent / ".env"
    env = _read_env(env_file)

    def file_path(value: str) -> Path:
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    def env_file_path(value: str) -> Path:
        candidate = Path(value).expanduser()
        return candidate if candidate.is_absolute() else (base.parent / candidate).resolve()

    entries = raw.get("models")
    if env.get("EDGEFIT_MODEL_PATH"):
        entries = [{
            "name": env.get("EDGEFIT_MODEL_NAME", "model"),
            "quantization": env.get("EDGEFIT_MODEL_QUANTIZATION", "Q4_K_M"),
            "path": str(env_file_path(env["EDGEFIT_MODEL_PATH"])),
        }]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Config must contain at least one model")
    models = []
    for item in entries:
        required = ("name", "quantization", "path")
        if not isinstance(item, dict) or not all(key in item for key in required):
            raise ValueError("Each model needs name, quantization, and path")
        if item["quantization"] not in {"Q4_K_M", "Q8_0"}:
            raise ValueError(f"Unsupported quantization: {item['quantization']}")
        models.append(Model(str(item["name"]), item["quantization"], file_path(item["path"])))
    task_file = file_path(str(raw.get("task_file", "")))
    profile = raw.get("device_profile", {})
    if not isinstance(profile, dict):
        raise ValueError("device_profile must be a mapping")
    return BenchmarkConfig(
        source=source,
        models=tuple(models),
        task_file=task_file,
        output_dir=file_path(str(raw.get("output_dir", "../results"))),
        llama_cli=env.get("LLAMA_CLI", str(raw.get("llama_cli", "llama-cli"))),
        seed=int(raw.get("seed", 42)),
        n_ctx=int(raw.get("n_ctx", 2048)),
        n_predict=int(raw.get("n_predict", 128)),
        device_profile=profile,
        n_gpu_layers=int(raw.get("n_gpu_layers", 0)),
        llama_server=env.get("LLAMA_SERVER", str(raw.get("llama_server", "llama-server"))),
    )


def _read_env(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE entries without requiring a dotenv dependency."""
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("\"'")
    return values
