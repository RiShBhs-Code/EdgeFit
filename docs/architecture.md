# Architecture

EdgeFit keeps its public surface to two CLI commands: `bench` accepts one YAML
file and `report` accepts one results directory. The benchmark runner owns the
workflow from validated config through JSON artifact. It calls llama.cpp as an
external process, hashes model files, gathers device metadata, loads task cases,
scores outputs, and aggregates timing metrics. That runner is the deep module;
the process callable is an internal seam so tests can replace the external
llama.cpp adapter without building or invoking an inference engine.

The result JSON is the durable interface between benchmarking and reporting.
Reports only read saved results, so a report can be regenerated without access
to a GPU, model, or llama.cpp. Missing measurements are null and shown as `n/a`.
The initial exact-match evaluator fits extraction tasks; rubric scoring requires
task-specific judgment and is left for a later milestone rather than guessed.

Milestone 1 targets desktop NVIDIA GPUs. Device discovery is best effort and
uses `nvidia-smi` when available. Peak memory sampling is not implemented yet
and is explicitly recorded as null. TTFT currently uses prompt-evaluation time
reported by llama.cpp as a proxy; the report and stored metric call this out as
`time_to_first_token_ms` pending validation across llama.cpp versions.
