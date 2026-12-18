# EdgeFit

EdgeFit benchmarks quantized small language models on a device profile and helps select a model and quantization level for an on-device task. It uses llama.cpp for inference, evaluates a fixed task set, and stores reproducible JSON runs with model hashes, backend version, seed, device details, performance metrics, and task scores.

## Quick start

Requirements: Python 3.11+, a local llama.cpp `llama-cli` build, and GGUF model files. For the first milestone, use a desktop NVIDIA GPU with 12 GB VRAM.

```powershell
cd edgefit
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
# Edit configs/example.yaml with your llama-cli and GGUF model paths.
edgefit bench --config configs/example.yaml
edgefit report results/
pytest
ruff check .
```

On macOS/Linux, create/activate the venv with `python3.11 -m venv .venv` and `source .venv/bin/activate`.

The example config expects one model file for each quantization. Paths are resolved relative to `configs/example.yaml`. The task set is a 20-example city extraction evaluation. Each `bench` run writes one JSON file per model. Peak RAM/VRAM are currently recorded as null because continuous memory sampling is not implemented; time to first token uses llama.cpp's prompt-evaluation timing as a proxy.

## Sample report

Placeholder layout only; no benchmark numbers have been measured or included.

| Model | Quantization | Prompt tok/s | Generation tok/s | TTFT (ms) | Exact match |
|---|---:|---:|---:|---:|---:|
| _No run yet_ | — | n/a | n/a | n/a | n/a |

## Roadmap

- [x] Desktop NVIDIA milestone scaffold with llama.cpp, GGUF configs, tasks, JSON results, and reports.
- [ ] Add peak RAM and VRAM sampling and validate TTFT measurement across llama.cpp builds.
- [ ] Add rubric-based task evaluation.
- [ ] Android benchmarking as the next platform milestone.

## Project layout

- `src/edgefit/`: runner, metrics, evaluation, reporting, config, and device detection.
- `configs/`: example benchmark configuration.
- `tasks/`: fixed evaluation cases.
- `results/`: ignored run artifacts; only the explanatory example is tracked.
- `tests/`: unit tests including a mocked llama.cpp process.
- `docs/`: architecture notes and initial decisions.

See [CONTRIBUTING.md](CONTRIBUTING.md) to develop or add a device profile.
