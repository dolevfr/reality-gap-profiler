from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ..config import GapParameters, SimulationConfig
from ..scenarios.language_pick_place import LanguagePickPlaceScenario, TASKS
from .perturbations import VisualPerturbation
from .policies import VLAPolicy
from .rollout import run_vla_episode


@dataclass(frozen=True)
class RobustnessCondition:
    name: str
    parameter_updates: dict[str, float]
    visual: VisualPerturbation | None = None


DEFAULT_CONDITIONS = (
    RobustnessCondition("nominal", {}),
    RobustnessCondition("camera_shift_12mm", {"camera_offset_x": 0.012}),
    RobustnessCondition("camera_yaw_10deg", {"camera_yaw_deg": 10.0}),
    RobustnessCondition("low_gripper_friction", {"gripper_friction": 0.45}),
    RobustnessCondition("latency_120ms", {"latency_ms": 120.0}),
    RobustnessCondition("image_noise", {}, VisualPerturbation(noise_std=22.0, seed=101)),
    RobustnessCondition("partial_occlusion", {}, VisualPerturbation(occlusion_fraction=0.16, seed=202)),
    RobustnessCondition("dim_and_blurred", {}, VisualPerturbation(brightness=0.65, blur_radius=1.4)),
)


def _write_report(frame: pd.DataFrame, output_dir: Path) -> Path:
    summary = (
        frame.groupby(["policy", "condition"], as_index=False)
        .agg(success_rate=("success", "mean"), episodes=("success", "size"), latency_ms=("mean_inference_latency_ms", "mean"))
    )
    summary.to_csv(output_dir / "robustness_summary.csv", index=False)
    pivot = summary.pivot(index="condition", columns="policy", values="success_rate")
    ax = pivot.plot(kind="bar", figsize=(11, 5), ylim=(0, 1), color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    ax.set_ylabel("Closed-loop success rate")
    ax.set_xlabel("")
    ax.set_title("VLA robustness under held-out reality gaps")
    ax.legend(title="Policy", loc="best")
    plt.xticks(rotation=28, ha="right")
    plt.tight_layout()
    plot_path = output_dir / "robustness.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    rows = "\n".join(
        f"<tr><td>{row.policy}</td><td>{row.condition}</td><td>{row.success_rate:.1%}</td>"
        f"<td>{int(row.episodes)}</td><td>{row.latency_ms:.1f}</td></tr>"
        for row in summary.itertuples()
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>VLA Robustness Report</title>
<style>body{{font-family:system-ui;max-width:1100px;margin:40px auto;color:#18202a}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}
img{{max-width:100%}}code{{background:#eef2f5;padding:2px 5px}}</style></head>
<body><h1>Closed-loop VLA robustness report</h1>
<p>Every policy receives only scene/wrist RGB, proprioceptive state, and the language task. Object coordinates are never exposed.</p>
<img src="robustness.png" alt="VLA robustness chart">
<table><thead><tr><th>Policy</th><th>Condition</th><th>Success</th><th>Episodes</th><th>Mean inference ms</th></tr></thead>
<tbody>{rows}</tbody></table></body></html>"""
    report = output_dir / "vla_report.html"
    report.write_text(html, encoding="utf-8")
    return report


def evaluate_policy_suite(
    policies: dict[str, VLAPolicy],
    output_dir: str | Path,
    *,
    conditions: tuple[RobustnessCondition, ...] = DEFAULT_CONDITIONS,
    episodes_per_condition: int = 4,
    seed: int = 700,
    simulation: SimulationConfig | None = None,
    policy_fps: int = 10,
    camera_size: int = 256,
    render_first_failure: bool = True,
) -> tuple[pd.DataFrame, Path]:
    """Evaluate policies on identical language tasks and held-out domain shifts."""

    if episodes_per_condition < 1:
        raise ValueError("episodes_per_condition must be positive")
    simulation = simulation or SimulationConfig(render_fps=10)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    rendered: set[tuple[str, str]] = set()
    for policy_name, policy in policies.items():
        for condition_index, condition in enumerate(conditions):
            for episode_index in range(episodes_per_condition):
                task = TASKS[episode_index % len(TASKS)]
                parameters = replace(GapParameters(), **condition.parameter_updates)
                episode_seed = seed + 1000 * condition_index + episode_index
                video = None
                key = (policy_name, condition.name)
                if render_first_failure and key not in rendered:
                    video = output_dir / "videos" / f"{policy_name}_{condition.name}_{episode_index:02d}.mp4"
                    rendered.add(key)
                result = run_vla_episode(
                    LanguagePickPlaceScenario(task),
                    parameters,
                    policy,
                    simulation,
                    seed=episode_seed,
                    episode_id=episode_index,
                    policy_fps=policy_fps,
                    camera_width=camera_size,
                    camera_height=camera_size,
                    video_path=video,
                    observation_transform=condition.visual,
                )
                row = result.as_record()
                row.update({"policy": policy_name, "condition": condition.name, "task": task.instruction})
                rows.append(row)
                pd.DataFrame(rows).to_csv(output_dir / "vla_rollouts.csv", index=False)
    frame = pd.DataFrame(rows)
    report = _write_report(frame, output_dir)
    metadata = {
        "policies": list(policies),
        "conditions": [condition.name for condition in conditions],
        "episodes_per_condition": episodes_per_condition,
        "seed": seed,
    }
    (output_dir / "evaluation_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return frame, report
