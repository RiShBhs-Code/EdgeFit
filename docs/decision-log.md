# Decision log

## 2026-12-01: Use llama.cpp as an external inference backend

EdgeFit will invoke the user's `llama-cli` binary rather than implement model
inference. This keeps the project focused on repeatable measurement and model
selection, and lets users choose their own llama.cpp build.

## 2026-12-01: Start with YAML configuration and GGUF paths

Models, quantization labels, task files, seeds, and runtime settings are
declared in YAML. Model files remain user supplied and are hashed for each run;
the repository does not redistribute multi-gigabyte weights.

## 2026-12-01: Persist self-describing JSON runs

Each model run writes one JSON artifact containing the config values, model
SHA-256, backend version when available, seed, device details, measurements,
evaluation score, and per-case outputs. Reports are derived from those files.

## 2026-12-01: Keep measurements honest when unavailable

Unavailable metrics are null. Peak memory sampling is deferred and TTFT uses
llama.cpp prompt-evaluation duration as a proxy. No benchmark numbers are
included as real results in the starter project.
