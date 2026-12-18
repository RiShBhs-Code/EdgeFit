"""EdgeFit command line."""

import argparse
import sys
from pathlib import Path

from edgefit.config import load_config
from edgefit.report import load_results, render_report, write_report
from edgefit.runner import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(prog="edgefit", description="Benchmark local GGUF models")
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("bench", help="run a configured benchmark")
    bench.add_argument("--config", required=True, type=Path)
    report = commands.add_parser("report", help="compare saved results")
    report.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "bench":
            paths = run_benchmark(load_config(args.config))
            for path in paths:
                print(path)
        else:
            print(render_report(load_results(args.directory)))
            print(f"\nWrote {write_report(args.directory)}")
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"edgefit: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
