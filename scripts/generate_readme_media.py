"""Regenerate the README's visual VLA/profiler ablation from MuJoCo.

This script intentionally uses a small learned pixel-language-action baseline so
the comparison is reproducible on a CPU laptop. It does not claim to be the
external SmolVLA checkpoint supported by the main LeRobot adapter.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.linear_model import Ridge

from reality_gap.config import GapParameters, SimulationConfig
from reality_gap.scenarios.language_pick_place import LanguagePickPlaceScenario, LanguagePickTask, TASKS
from reality_gap.vla.cameras import MuJoCoCameraRig
from reality_gap.vla.diagnostic_policy import (
    LinearVisualCalibrator,
    PixelLanguageActionPolicy,
    visual_features,
)
from reality_gap.vla.rollout import run_vla_episode


ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"
MODEL_PATH = MEDIA / "pixel_language_calibrators.json"
CAMERA_SIZE = 128


def _annotate(image: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas, "RGBA")
    font_root = Path("/usr/share/fonts/truetype/dejavu")
    title_font = ImageFont.truetype(font_root / "DejaVuSans-Bold.ttf", 15)
    subtitle_font = ImageFont.truetype(font_root / "DejaVuSans.ttf", 12)
    draw.rectangle((0, 0, canvas.width, 48), fill=(7, 11, 18, 235))
    draw.text((12, 6), title, font=title_font, fill=(245, 248, 252, 255))
    if subtitle:
        draw.text((12, 27), subtitle, font=subtitle_font, fill=(170, 188, 210, 255))
    return np.asarray(canvas)


def train_calibrators() -> dict[str, LinearVisualCalibrator]:
    """Fit nominal and profiler-targeted RGB projections from rendered samples."""

    scenario = LanguagePickPlaceScenario(LanguagePickTask("orange", "green"))
    parameters = GapParameters()
    model = mujoco.MjModel.from_xml_string(scenario.build_mjcf(parameters))
    mount_id = model.body("scene_camera_mount").id
    samples: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
        "without_profiler": ([], []),
        "with_profiler": ([], []),
    }
    with MuJoCoCameraRig(model, width=CAMERA_SIZE, height=CAMERA_SIZE) as cameras:
        for profile_name, count in (("without_profiler", 32), ("with_profiler", 72)):
            features, targets = samples[profile_name]
            anchor_relative = profile_name == "with_profiler"
            for index in range(count):
                color = "orange" if index % 2 == 0 else "blue"
                offset = 0.0
                if anchor_relative:
                    offset = float(np.random.default_rng(1000 + index).uniform(-0.030, 0.030))
                model.body_pos[mount_id, 0] = offset
                data = mujoco.MjData(model)
                sample_scenario = LanguagePickPlaceScenario(LanguagePickTask(color, "green"))
                runtime = sample_scenario.initialize(
                    model,
                    data,
                    parameters,
                    np.random.default_rng(2000 + index),
                    0.02,
                )
                sample_scenario.prepare_policy_episode(model, data, runtime)
                image = cameras.capture(data, ("scene",))["scene"]
                features.append(visual_features(image, color, anchor_relative=anchor_relative))
                targets.append(np.asarray(runtime.state["actual_object_xy"], dtype=float))

    calibrators: dict[str, LinearVisualCalibrator] = {}
    for name, (features, targets) in samples.items():
        regressor = Ridge(alpha=1e-5).fit(np.asarray(features), np.asarray(targets))
        calibrators[name] = LinearVisualCalibrator(
            coefficients=regressor.coef_,
            intercept=regressor.intercept_,
            anchor_relative=name == "with_profiler",
        )
    MODEL_PATH.write_text(
        json.dumps({name: calibrator.as_dict() for name, calibrator in calibrators.items()}, indent=2),
        encoding="utf-8",
    )
    return calibrators


def render_sensor_views() -> None:
    """Render one instant from operator, scene-policy and wrist-policy cameras."""

    scenario = LanguagePickPlaceScenario(LanguagePickTask("blue", "green"))
    parameters = GapParameters()
    model = mujoco.MjModel.from_xml_string(scenario.build_mjcf(parameters))
    data = mujoco.MjData(model)
    runtime = scenario.initialize(model, data, parameters, np.random.default_rng(17), 0.02)
    runtime.policy = scenario.demonstration_policy(model, data, runtime, parameters, 0.02)
    scenario.prepare_policy_episode(model, data, runtime)
    # Keep the tool at its task-independent home pose. From here the wrist
    # camera sees the full work surface instead of an extreme close-up.
    with MuJoCoCameraRig(model, width=320, height=240) as cameras:
        images = cameras.capture(data, ("overview", "scene", "wrist"))
    panels = [
        _annotate(images["overview"], "External observer", "Used only for human inspection"),
        _annotate(images["scene"], "Robot scene camera", "VLA observation.images.scene"),
        _annotate(images["wrist"], "Robot wrist camera", "VLA observation.images.wrist"),
    ]
    Image.fromarray(np.concatenate(panels, axis=1)).save(MEDIA / "vla_three_perspectives.png")


def _run_policy(
    calibrator: LinearVisualCalibrator,
    policy_name: str,
    offset: float,
    task: LanguagePickTask,
    seed: int,
    video_path: Path | None = None,
    camera_size: int = 96,
):
    policy = PixelLanguageActionPolicy(calibrator, name=policy_name, policy_fps=10)
    result = run_vla_episode(
        LanguagePickPlaceScenario(task),
        GapParameters(camera_offset_x=offset),
        policy,
        SimulationConfig(episode_seconds=5.6, render_fps=10, width=640, height=480),
        seed=seed,
        policy_fps=10,
        camera_width=camera_size,
        camera_height=camera_size,
        video_path=video_path,
        video_overlay=video_path is None,
    )
    return result


def evaluate_ablation(calibrators: dict[str, LinearVisualCalibrator]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for offset_mm in (-25, -12, 0, 12, 25):
        for task_index, task in enumerate(TASKS):
            seed = 400 + task_index
            for key, label in (
                ("without_profiler", "Nominal-only"),
                ("with_profiler", "Profiler-targeted"),
            ):
                result = _run_policy(
                    calibrators[key],
                    label,
                    offset_mm / 1000.0,
                    task,
                    seed,
                    camera_size=96,
                )
                rows.append(
                    {
                        "policy": label,
                        "camera_shift_mm": offset_mm,
                        "task": task.instruction,
                        "success": result.success,
                        "failure_mode": result.failure_mode,
                        "placement_error_mm": 1000.0 * float(result.metrics["placement_error_m"]),
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(MEDIA / "vla_profiler_ablation.csv", index=False)
    summary = frame.groupby(["policy", "camera_shift_mm"], as_index=False).agg(
        success_rate=("success", "mean")
    )
    colors = {"Nominal-only": "#e45756", "Profiler-targeted": "#2a9d8f"}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 5.0
    for index, policy in enumerate(("Nominal-only", "Profiler-targeted")):
        values = summary[summary.policy == policy]
        positions = values.camera_shift_mm.to_numpy() + (-width / 2 if index == 0 else width / 2)
        ax.bar(positions, values.success_rate, width=width, label=policy, color=colors[policy])
    ax.axvline(0, color="#566573", linewidth=1, linestyle="--")
    ax.set_ylim(0, 1.08)
    ax.set_xticks([-25, -12, 0, 12, 25])
    ax.set_xlabel("Held-out scene-camera X shift (mm)")
    ax.set_ylabel("Closed-loop task success")
    ax.set_title("Profiler-targeted visual calibration recovers camera-shift failures")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(MEDIA / "vla_profiler_ablation.png", dpi=180)
    plt.close(fig)
    return frame


def render_comparison(calibrators: dict[str, LinearVisualCalibrator]) -> None:
    task = LanguagePickTask("orange", "green")
    offset = 0.025
    paths = {
        "without_profiler": MEDIA / "vla_without_profiler.mp4",
        "with_profiler": MEDIA / "vla_with_profiler.mp4",
    }
    results = {
        key: _run_policy(
            calibrators[key],
            "Nominal-only" if key == "without_profiler" else "Profiler-targeted",
            offset,
            task,
            seed=903,
            video_path=path,
            camera_size=192,
        )
        for key, path in paths.items()
    }
    readers = {key: imageio.get_reader(path) for key, path in paths.items()}
    frames = {key: [np.asarray(frame) for frame in reader] for key, reader in readers.items()}
    for reader in readers.values():
        reader.close()
    count = min(len(value) for value in frames.values())
    combined: list[np.ndarray] = []
    for index in range(count):
        left = _annotate(
            frames["without_profiler"][index],
            f"WITHOUT PROFILER — {results['without_profiler'].failure_mode.upper()}",
            "+25 mm held-out camera shift",
        )
        right = _annotate(
            frames["with_profiler"][index],
            f"WITH PROFILER — {results['with_profiler'].failure_mode.upper()}",
            "targeted camera-shift calibration",
        )
        combined.append(np.concatenate([left, right], axis=1))
    comparison_mp4 = MEDIA / "vla_profiler_before_after.mp4"
    with imageio.get_writer(comparison_mp4, fps=10, codec="libx264", quality=7, macro_block_size=1) as writer:
        for frame in combined:
            writer.append_data(frame)
    gif_frames = [Image.fromarray(frame).resize((640, 320), Image.Resampling.LANCZOS) for frame in combined[::2]]
    gif_frames[0].save(
        MEDIA / "vla_profiler_before_after.gif",
        save_all=True,
        append_images=gif_frames[1:],
        duration=200,
        loop=0,
        optimize=True,
    )
    (MEDIA / "vla_profiler_before_after.json").write_text(
        json.dumps(
            {
                key: {
                    "success": result.success,
                    "failure_mode": result.failure_mode,
                    "placement_error_mm": 1000.0 * float(result.metrics["placement_error_m"]),
                }
                for key, result in results.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    MEDIA.mkdir(parents=True, exist_ok=True)
    calibrators = train_calibrators()
    render_sensor_views()
    frame = evaluate_ablation(calibrators)
    render_comparison(calibrators)
    summary = frame.groupby("policy").success.mean()
    print(summary.to_string())
    print(f"Wrote README media to {MEDIA}")


if __name__ == "__main__":
    main()
