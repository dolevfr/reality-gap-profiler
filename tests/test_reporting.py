from pathlib import Path

import pandas as pd

from reality_gap.analysis import AnalysisResult
from reality_gap.reporting import generate_report


def test_report_is_self_contained_except_copied_assets(tmp_path):
    plots = {}
    for name in ["importance", "failures", "heatmap"]:
        path = tmp_path / f"{name}.png"
        path.write_bytes(b"png")
        plots[name] = str(path)
    frame = pd.DataFrame([{"episode_id": 0, "success": True, "failure_mode": "success", "video_path": None}])
    importance = pd.DataFrame([{"parameter": "latency_ms", "importance": 0.5, "bootstrap_p05": 0.2, "bootstrap_p95": 0.7}])
    result = AnalysisResult(importance, ["Measure latency."], 0.8, 0.9, plots)
    report = generate_report(frame, result, tmp_path)
    assert report.exists()
    html = report.read_text(encoding="utf-8")
    assert "Reality Gap Profiler" in html
    assert "latency ms" in html
    assert (tmp_path / "summary.json").exists()

