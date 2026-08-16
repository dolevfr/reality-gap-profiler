from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import warnings

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "reality-gap-mpl"))
warnings.filterwarnings("ignore", message="Unable to import Axes3D")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


NON_FEATURES = {
    "scenario", "episode_id", "seed", "success", "failure_mode", "final_object_x", "final_object_y",
    "final_object_z", "placement_error_m", "max_object_z", "first_contact_s",
    "dropped_after_lift", "duration_s", "video_path",
    "insertion_depth_m", "alignment_error_m", "min_tip_z", "max_contact_force_n", "contact_count",
}


@dataclass
class AnalysisResult:
    importances: pd.DataFrame
    recommendations: list[str]
    balanced_accuracy: float | None
    roc_auc: float | None
    plots: dict[str, str]


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column not in NON_FEATURES and pd.api.types.is_numeric_dtype(frame[column])]


def analyze(frame: pd.DataFrame, output_dir: str | Path, *, seed: int = 0, bootstrap_samples: int = 80) -> AnalysisResult:
    if frame.empty:
        raise ValueError("Cannot analyze an empty rollout table")
    output_dir = Path(output_dir)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    features = feature_columns(frame)
    x = frame[features].astype(float)
    y = frame["success"].astype(int)
    balanced_accuracy: float | None = None
    auc: float | None = None

    if y.nunique() >= 2 and len(frame) >= 12:
        min_class = int(y.value_counts().min())
        splits = min(5, min_class)
        model = RandomForestClassifier(n_estimators=350, min_samples_leaf=3, class_weight="balanced", random_state=seed, n_jobs=-1)
        if splits >= 2:
            cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)
            probabilities = cross_val_predict(model, x, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
            balanced_accuracy = float(balanced_accuracy_score(y, probabilities >= 0.5))
            auc = float(roc_auc_score(y, probabilities))
        model.fit(x, y)
        permutation = permutation_importance(model, x, y, n_repeats=20, random_state=seed, scoring="balanced_accuracy")
        base = permutation.importances_mean
        rng = np.random.default_rng(seed)
        bootstrap = []
        for _ in range(max(1, bootstrap_samples)):
            indices = rng.integers(0, len(frame), len(frame))
            boot_x, boot_y = x.iloc[indices], y.iloc[indices]
            if boot_y.nunique() < 2:
                continue
            boot_model = RandomForestClassifier(n_estimators=32, min_samples_leaf=3, class_weight="balanced", random_state=int(rng.integers(1_000_000)), n_jobs=-1)
            boot_model.fit(boot_x, boot_y)
            boot_permutation = permutation_importance(
                boot_model,
                boot_x,
                boot_y,
                n_repeats=2,
                random_state=int(rng.integers(1_000_000)),
                scoring="balanced_accuracy",
            )
            bootstrap.append(np.clip(boot_permutation.importances_mean, 0.0, None))
        if bootstrap:
            boot_array = np.asarray(bootstrap)
            low, high = np.quantile(boot_array, [0.05, 0.95], axis=0)
        else:
            low = high = np.zeros(len(features))
    else:
        base = np.zeros(len(features))
        low = high = np.zeros(len(features))

    importances = pd.DataFrame({"parameter": features, "importance": base, "bootstrap_p05": low, "bootstrap_p95": high})
    importances["importance"] = importances["importance"].clip(lower=0)
    importances = importances.sort_values("importance", ascending=False).reset_index(drop=True)
    importances.to_csv(output_dir / "parameter_importance.csv", index=False)

    recommendations = build_recommendations(frame, importances)
    (output_dir / "calibration_checklist.txt").write_text("\n".join(f"{idx + 1}. {item}" for idx, item in enumerate(recommendations)) + "\n", encoding="utf-8")
    plots = {
        "importance": str(_plot_importance(importances, plots_dir / "parameter_importance.png")),
        "failures": str(_plot_failures(frame, plots_dir / "failure_modes.png")),
        "heatmap": str(_plot_top_heatmap(frame, importances, plots_dir / "top_parameter_heatmap.png")),
    }
    return AnalysisResult(importances, recommendations, balanced_accuracy, auc, plots)


def build_recommendations(frame: pd.DataFrame, importances: pd.DataFrame, limit: int = 5) -> list[str]:
    messages = {
        "gripper_friction": "Measure gripper-pad/object friction and include low-friction SKUs in validation.",
        "object_friction": "Characterize object/table friction; validate sliding and settling behavior.",
        "object_mass": "Weigh representative SKUs and reproduce the real mass distribution.",
        "object_size_scale": "Measure SKU dimensions and test grasp clearance at distribution extremes.",
        "camera_yaw_deg": "Calibrate camera yaw/extrinsics and monitor mount drift.",
        "camera_offset_x": "Calibrate camera X translation and verify it after workcell maintenance.",
        "camera_offset_y": "Calibrate camera Y translation and verify it after workcell maintenance.",
        "latency_ms": "Measure end-to-end observation-to-action latency, including P95 jitter.",
        "actuator_strength": "Identify actuator response under payload and reproduce torque/force limits.",
    }
    ranked = importances[importances["importance"] > 0]["parameter"].head(limit).tolist()
    if not ranked:
        ranked = importances["parameter"].head(limit).tolist()
    result = [messages.get(name, f"Calibrate {name} against the physical workcell.") for name in ranked]
    success_rate = float(frame["success"].mean())
    result.append(f"Re-run the held-out sweep after calibration; current simulated success rate is {success_rate:.1%}.")
    return result


def _plot_importance(importances: pd.DataFrame, path: Path) -> Path:
    figure, axis = plt.subplots(figsize=(8.5, 4.8))
    ordered = importances.sort_values("importance")
    axis.barh(ordered["parameter"], ordered["importance"], color="#1473e6")
    axis.set_xlabel("Permutation importance (balanced accuracy decrease)")
    axis.set_title("Which reality gaps drive task failure?")
    axis.grid(axis="x", alpha=0.22)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _plot_failures(frame: pd.DataFrame, path: Path) -> Path:
    counts = frame["failure_mode"].value_counts().sort_values()
    colors = ["#20a36a" if name == "success" else "#ef6c45" for name in counts.index]
    figure, axis = plt.subplots(figsize=(8.5, 4.5))
    axis.barh(counts.index, counts.values, color=colors)
    axis.set_xlabel("Episodes")
    axis.set_title("Rollout outcomes")
    axis.grid(axis="x", alpha=0.22)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _plot_top_heatmap(frame: pd.DataFrame, importances: pd.DataFrame, path: Path) -> Path:
    ranked = importances["parameter"].tolist()
    first = ranked[0]
    second = ranked[1] if len(ranked) > 1 else ranked[0]
    bins = 5
    x_bin = pd.cut(frame[first], bins=bins, duplicates="drop")
    y_bin = pd.cut(frame[second], bins=bins, duplicates="drop")
    table = frame.assign(_x=x_bin, _y=y_bin).pivot_table(index="_y", columns="_x", values="success", aggfunc="mean", observed=False)
    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    image = axis.imshow(table.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto", origin="lower")
    axis.set_xticks(range(len(table.columns)), [f"{interval.mid:.3g}" for interval in table.columns], rotation=30)
    axis.set_yticks(range(len(table.index)), [f"{interval.mid:.3g}" for interval in table.index])
    axis.set_xlabel(first)
    axis.set_ylabel(second)
    axis.set_title("Success rate across the two highest-ranked gaps")
    figure.colorbar(image, ax=axis, label="Success rate")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path
