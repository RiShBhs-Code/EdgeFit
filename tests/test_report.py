import json

from edgefit.report import render_report, write_report


def test_report_contains_comparison_and_handles_missing_metrics(tmp_path):
    result = {
        "model": {"name": "tiny", "quantization": "Q4_K_M"},
        "metrics": {"generation_tokens_per_second": 12.5},
        "evaluation": {"correct": 18, "total": 20, "score": 0.9},
    }
    report = render_report([result])
    assert "tiny" in report and "12.50" in report and "18/20 (90.0%)" in report
    assert "n/a" in report
    (tmp_path / "result.json").write_text(json.dumps(result), encoding="utf-8")
    assert write_report(tmp_path).is_file()
