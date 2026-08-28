from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable
from collections import deque

import imageio.v2 as imageio
import mujoco
import numpy as np

from ..config import SimulationConfig
from ..scenarios.base import Scenario
from ..simulation import RolloutResult, _overlay_frame
from .cameras import MuJoCoCameraRig
from .policies import VLAPolicy
from .types import VLAObservation, validate_action


def _clip_controls(model: mujoco.MjModel, controls: np.ndarray) -> np.ndarray:
    return np.clip(
        np.asarray(controls, dtype=float),
        model.actuator_ctrlrange[:, 0],
        model.actuator_ctrlrange[:, 1],
    )


def run_vla_episode(
    scenario: Scenario,
    parameters: Any,
    policy: VLAPolicy,
    simulation: SimulationConfig | None = None,
    *,
    seed: int = 0,
    episode_id: int = 0,
    policy_fps: int = 10,
    camera_width: int = 256,
    camera_height: int = 256,
    video_path: str | Path | None = None,
    video_overlay: bool = True,
    observation_transform: Callable[[dict[str, np.ndarray], int], dict[str, np.ndarray]] | None = None,
) -> RolloutResult:
    """Execute a VLA in a pixel-only, closed observation/action loop."""

    simulation = simulation or SimulationConfig()
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(scenario.build_mjcf(parameters))
    data = mujoco.MjData(model)
    runtime = scenario.initialize(model, data, parameters, rng, simulation.control_dt)
    scenario.prepare_policy_episode(model, data, runtime)
    instruction = scenario.instruction(runtime)
    policy.reset(instruction)
    substeps = max(1, int(round(simulation.control_dt / model.opt.timestep)))
    total_steps = int(round(simulation.episode_seconds / simulation.control_dt))
    inference_interval = max(1, int(round(1.0 / (policy_fps * simulation.control_dt))))
    video_interval = max(1, int(round(1.0 / (simulation.render_fps * simulation.control_dt))))
    action = scenario.observation_state(model, data, runtime).astype(np.float32)
    requested_action = action.copy()
    latency_ms = max(0.0, float(getattr(parameters, "latency_ms", 0.0)))
    delay_steps = int(round(latency_ms / (1000.0 * simulation.control_dt)))
    delayed_actions: deque[np.ndarray] = deque([action.copy() for _ in range(delay_steps)])
    latencies: list[float] = []
    inference_count = 0
    writer = None
    resolved_video = None
    if video_path is not None:
        output = Path(video_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(output, fps=simulation.render_fps, codec="libx264", quality=7, macro_block_size=1)
        resolved_video = str(output)

    with MuJoCoCameraRig(model, width=camera_width, height=camera_height) as cameras:
        try:
            last_images: dict[str, np.ndarray] | None = None
            for step in range(total_steps):
                time_s = step * simulation.control_dt
                if step % inference_interval == 0:
                    last_images = cameras.capture(data, scenario.policy_cameras)
                    policy_images = last_images
                    if observation_transform is not None:
                        policy_images = observation_transform(last_images, inference_count)
                    observation = VLAObservation(
                        images=policy_images,
                        state=scenario.observation_state(model, data, runtime),
                        task=instruction,
                        timestamp_s=time_s,
                        metadata={"policy": policy.name},
                    )
                    started = time.perf_counter()
                    requested_action = validate_action(policy.select_action(observation))
                    latencies.append(time.perf_counter() - started)
                    inference_count += 1

                delayed_actions.append(requested_action.copy())
                action = delayed_actions.popleft()
                data.ctrl[:] = _clip_controls(model, scenario.controls_from_action(action))
                for _ in range(substeps):
                    mujoco.mj_step(model, data)
                    scenario.after_substep(model, data, runtime, time_s)
                scenario.after_control_step(model, data, runtime, time_s)

                if writer is not None and step % video_interval == 0:
                    last_images = cameras.capture(data, scenario.policy_cameras)
                    frame = np.concatenate([last_images["scene"], last_images["wrist"]], axis=1)
                    lines = [
                        f"Closed-loop VLA  |  {policy.name}  |  episode {episode_id:04d}",
                        f"task: {instruction}",
                        f"t={time_s:4.2f}s  inference={inference_count}",
                        f"action=({action[0]:+.3f}, {action[1]:+.3f}, {action[2]:+.3f}, {action[3]:.3f})",
                    ]
                    writer.append_data(_overlay_frame(frame, lines) if video_overlay else frame)
        finally:
            if writer is not None:
                writer.close()

    evaluation = scenario.evaluate(model, data, runtime, parameters)
    metrics = dict(evaluation.metrics)
    metrics.update({
        "policy_name": policy.name,
        "instruction": instruction,
        "inference_count": inference_count,
        "mean_inference_latency_ms": 1000.0 * float(np.mean(latencies)) if latencies else None,
        "p95_inference_latency_ms": 1000.0 * float(np.percentile(latencies, 95)) if latencies else None,
    })
    return RolloutResult(
        scenario=scenario.name,
        episode_id=episode_id,
        seed=seed,
        success=evaluation.success,
        failure_mode=evaluation.failure_mode,
        duration_s=float(data.time),
        parameters=parameters.as_dict(),
        metrics=metrics,
        video_path=resolved_video,
    )
