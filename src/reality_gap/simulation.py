from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
from typing import Any

# MuJoCo chooses its OpenGL backend at import time. EGL supports both Mesa
# software rendering and NVIDIA systems, making CLI rendering headless-safe.
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np

from .config import GapParameters, SimulationConfig
from .scenarios.base import Scenario
from .scenarios.peg_in_hole import PegInHoleScenario, PegParameters
from .scenarios.pick_place import PickPlaceScenario


@dataclass
class RolloutResult:
    scenario: str
    episode_id: int
    seed: int
    success: bool
    failure_mode: str
    duration_s: float
    parameters: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, float | bool | None] = field(default_factory=dict)
    video_path: str | None = None

    def as_record(self) -> dict[str, Any]:
        record = asdict(self)
        parameters = record.pop("parameters")
        metrics = record.pop("metrics")
        record.update(parameters)
        record.update(metrics)
        return record

    def __getattr__(self, name: str) -> Any:
        """Preserve convenient metric attributes used by the v0.1 API."""

        metrics = self.__dict__.get("metrics", {})
        if name in metrics:
            return metrics[name]
        raise AttributeError(name)


def _overlay_frame(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    """Add a compact diagnostic overlay using only MuJoCo/imageio dependencies."""

    try:
        from PIL import Image, ImageDraw

        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image, "RGBA")
        height = 18 * len(lines) + 16
        draw.rounded_rectangle((10, 10, 375, 10 + height), radius=8, fill=(8, 12, 18, 205))
        for idx, line in enumerate(lines):
            draw.text((20, 18 + 18 * idx), line, fill=(238, 244, 252, 255))
        return np.asarray(image)
    except ImportError:
        return frame


def _make_renderer(model: mujoco.MjModel, height: int, width: int) -> mujoco.Renderer:
    return mujoco.Renderer(model, height=height, width=width)


def run_scenario_episode(
    scenario: Scenario,
    params: Any,
    sim: SimulationConfig | None = None,
    *,
    seed: int = 0,
    episode_id: int = 0,
    video_path: str | Path | None = None,
    camera: str | None = None,
) -> RolloutResult:
    """Run any registered scenario through the shared simulation engine."""

    sim = sim or SimulationConfig()
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(scenario.build_mjcf(params))
    data = mujoco.MjData(model)
    runtime = scenario.initialize(model, data, params, rng, sim.control_dt)
    substeps = max(1, int(round(sim.control_dt / model.opt.timestep)))
    total_steps = int(round(sim.episode_seconds / sim.control_dt))
    render_interval = max(1, int(round(1.0 / (sim.render_fps * sim.control_dt))))
    selected_camera = camera or scenario.default_camera
    renderer = _make_renderer(model, sim.height, sim.width) if video_path else None
    writer = None
    resolved_video: str | None = None
    if video_path:
        output = Path(video_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(output, fps=sim.render_fps, codec="libx264", quality=7, macro_block_size=1)
        resolved_video = str(output)

    last_stage = "warmup"
    try:
        for step in range(total_steps):
            time_s = step * sim.control_dt
            command = runtime.policy.command(time_s)
            last_stage = command.stage
            data.ctrl[:] = command.controls()
            for _ in range(substeps):
                mujoco.mj_step(model, data)
                scenario.after_substep(model, data, runtime, time_s)
            scenario.after_control_step(model, data, runtime, time_s)

            if writer is not None and renderer is not None and step % render_interval == 0:
                renderer.update_scene(data, camera=selected_camera)
                frame = renderer.render()
                lines = scenario.overlay_lines(model, data, runtime, params, episode_id, time_s, last_stage)
                writer.append_data(_overlay_frame(frame, lines))
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    evaluation = scenario.evaluate(model, data, runtime, params)
    return RolloutResult(
        scenario=scenario.name,
        episode_id=episode_id,
        seed=seed,
        success=evaluation.success,
        failure_mode=evaluation.failure_mode,
        duration_s=float(data.time),
        parameters=params.as_dict(),
        metrics=evaluation.metrics,
        video_path=resolved_video,
    )


def run_episode(
    params: GapParameters,
    sim: SimulationConfig | None = None,
    **kwargs: Any,
) -> RolloutResult:
    """Backward-compatible pick-and-place entry point."""

    return run_scenario_episode(PickPlaceScenario(), params, sim, **kwargs)


def run_peg_episode(
    params: PegParameters,
    sim: SimulationConfig | None = None,
    **kwargs: Any,
) -> RolloutResult:
    return run_scenario_episode(PegInHoleScenario(), params, sim, **kwargs)
