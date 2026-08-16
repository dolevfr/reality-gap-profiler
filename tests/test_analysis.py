import pandas as pd

from reality_gap.analysis import analyze, build_recommendations, feature_columns


def synthetic_frame(n=60):
    rows = []
    for index in range(n):
        yaw = -12 + 24 * index / (n - 1)
        success = abs(yaw) < 5
        rows.append({
            "episode_id": index, "seed": index, "success": success, "failure_mode": "success" if success else "perception_miss",
            "placement_error_m": 0.01 if success else 0.2, "camera_yaw_deg": yaw,
            "object_mass": 0.085, "video_path": None,
        })
    return pd.DataFrame(rows)


def test_feature_selection_excludes_outcomes():
    columns = feature_columns(synthetic_frame())
    assert "camera_yaw_deg" in columns
    assert "placement_error_m" not in columns
    assert "success" not in columns


def test_analysis_outputs_ranked_files(tmp_path):
    result = analyze(synthetic_frame(), tmp_path, bootstrap_samples=5)
    assert result.importances.iloc[0]["parameter"] == "camera_yaw_deg"
    assert (tmp_path / "parameter_importance.csv").exists()
    assert (tmp_path / "calibration_checklist.txt").exists()
    assert all((tmp_path / "plots" / name).exists() for name in ["parameter_importance.png", "failure_modes.png", "top_parameter_heatmap.png"])


def test_recommendations_are_actionable():
    frame = synthetic_frame()
    importances = pd.DataFrame({"parameter": ["latency_ms"], "importance": [0.8]})
    recommendations = build_recommendations(frame, importances)
    assert "end-to-end" in recommendations[0]
