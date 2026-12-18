# Contributing

## Development setup

Use Python 3.11 or newer. From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

On macOS/Linux, use `python3.11 -m venv .venv` and `source .venv/bin/activate`.

## Verify changes

```powershell
pytest
ruff check .
```

Tests use temporary files and a mocked llama.cpp subprocess; a local model or GPU is not needed.

## Add a model config

Copy `configs/example.yaml` or add an entry to it. Set `name`, `quantization` (`Q4_K_M` or `Q8_0`), and `path` to an existing GGUF file. Paths resolve relative to the YAML file. Set `llama_cli` to the executable name or path for your llama.cpp build, then run:

```powershell
edgefit bench --config configs/example.yaml
edgefit report results/
```

The run artifact records the model SHA-256, backend version when reported, seed, config values, device details, and evaluation outputs. Do not submit model weights or claim unmeasured values as benchmark results.

## Add a device profile

Describe the device under `device_profile` in a config, including a readable label and known RAM/VRAM or runtime details. Device discovery automatically records host OS, CPU, architecture, available system RAM on supported platforms, and NVIDIA GPU name/total VRAM when `nvidia-smi` is available. Keep measured hardware facts in result artifacts; profile labels alone are not measurements. For a new detection adapter, update `src/edgefit/device.py`, add tests that cover both present and absent hardware tools, and document the behavior in `docs/architecture.md` and `docs/decision-log.md`.
