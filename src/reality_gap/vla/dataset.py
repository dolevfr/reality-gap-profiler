from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from ..config import GapParameters, SimulationConfig
from ..scenarios.base import Scenario
from ..scenarios.language_pick_place import LanguagePickPlaceScenario, TASKS
from ..scenarios.peg_in_hole import PegInHoleScenario, PegParameters
from ..simulation import RolloutResult
from .cameras import MuJoCoCameraRig
from .types import ACTION_DIM, STATE_DIM, VLAObservation, validate_action


@dataclass(frozen=True)
class DemonstrationFrame:
    observation: VLAObservation
    action: np.ndarray


@dataclass(frozen=True)
class DemonstrationEpisode:
    frames: list[DemonstrationFrame]
    result: RolloutResult
    instruction: str


def _clip_controls(model: mujoco.MjModel, controls: np.ndarray) -> np.ndarray:
    low = model.actuator_ctrlrange[:, 0]
    high = model.actuator_ctrlrange[:, 1]
    return np.clip(np.asarray(controls, dtype=float), low, high)


def collect_expert_episode(
    scenario: Scenario,
    parameters: Any,
    simulation: SimulationConfig,
    *,
    seed: int,
    episode_id: int = 0,
    dataset_fps: int = 10,
    camera_width: int = 256,
    camera_height: int = 256,
) -> DemonstrationEpisode:
    """Record pixel/state/action demonstrations from a scenario's expert."""

    if dataset_fps <= 0:
        raise ValueError("dataset_fps must be positive")
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(scenario.build_mjcf(parameters))
    data = mujoco.MjData(model)
    runtime = scenario.initialize(model, data, parameters, rng, simulation.control_dt)
    runtime.policy = scenario.demonstration_policy(
        model,
        data,
        runtime,
        parameters,
        simulation.control_dt,
    )
    scenario.prepare_policy_episode(model, data, runtime)
    instruction = scenario.instruction(runtime)
    substeps = max(1, int(round(simulation.control_dt / model.opt.timestep)))
    total_steps = int(round(simulation.episode_seconds / simulation.control_dt))
    record_interval = max(1, int(round(1.0 / (dataset_fps * simulation.control_dt))))
    frames: list[DemonstrationFrame] = []

    with MuJoCoCameraRig(model, width=camera_width, height=camera_height) as cameras:
        for step in range(total_steps):
            time_s = step * simulation.control_dt
            command = runtime.policy.command(time_s)
            action = validate_action(scenario.command_action(command))
            if step % record_interval == 0:
                observation = VLAObservation(
                    images=cameras.capture(data, scenario.policy_cameras),
                    state=scenario.observation_state(model, data, runtime),
                    task=instruction,
                    timestamp_s=time_s,
                    metadata={"stage": command.stage},
                )
                observation.validate()
                frames.append(DemonstrationFrame(observation, action.copy()))

            data.ctrl[:] = _clip_controls(model, scenario.controls_from_action(action))
            for _ in range(substeps):
                mujoco.mj_step(model, data)
                scenario.after_substep(model, data, runtime, time_s)
            scenario.after_control_step(model, data, runtime, time_s)

    evaluation = scenario.evaluate(model, data, runtime, parameters)
    result = RolloutResult(
        scenario=scenario.name,
        episode_id=episode_id,
        seed=seed,
        success=evaluation.success,
        failure_mode=evaluation.failure_mode,
        duration_s=float(data.time),
        parameters=parameters.as_dict(),
        metrics=evaluation.metrics,
    )
    return DemonstrationEpisode(frames, result, instruction)


def lerobot_features(width: int, height: int, *, use_videos: bool) -> dict[str, dict[str, Any]]:
    visual_dtype = "video" if use_videos else "image"
    visual = {
        "dtype": visual_dtype,
        "shape": (height, width, 3),
        "names": ["height", "width", "channels"],
    }
    return {
        "observation.images.scene": dict(visual),
        "observation.images.wrist": dict(visual),
        "observation.state": {
            "dtype": "float32",
            "shape": (STATE_DIM,),
            "names": ["x", "y", "z", "grip"],
        },
        "action": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": ["x", "y", "z", "grip"],
        },
    }


def _default_episode_factory(
    scenario_name: str,
    simulation: SimulationConfig,
    profile: str,
) -> Callable[[int, int], tuple[Scenario, Any]]:
    normalized = scenario_name.replace("_", "-").lower()

    def factory(index: int, seed: int) -> tuple[Scenario, Any]:
        rng = np.random.default_rng(seed)
        if normalized in {"language-pick-place", "vla-pick-place"}:
            # Rotate tasks independently of simulator randomness so all language
            # combinations receive balanced coverage.
            if profile == "nominal":
                parameters = GapParameters()
            elif profile == "broad":
                parameters = GapParameters(
                    object_mass=float(rng.uniform(0.055, 0.145)),
                    object_friction=float(rng.uniform(0.55, 1.25)),
                    gripper_friction=float(rng.uniform(0.75, 1.85)),
                    object_size_scale=float(rng.uniform(0.88, 1.12)),
                    camera_yaw_deg=float(rng.uniform(-12.0, 12.0)),
                    camera_offset_x=float(rng.uniform(-0.025, 0.025)),
                    camera_offset_y=float(rng.uniform(-0.018, 0.018)),
                    actuator_strength=float(rng.uniform(0.82, 1.18)),
                )
            elif profile == "targeted":
                sign = -1.0 if index % 2 else 1.0
                parameters = GapParameters(
                    camera_offset_x=sign * float(rng.uniform(0.008, 0.025)),
                    gripper_friction=float(rng.uniform(0.65, 1.15)),
                    camera_yaw_deg=float(rng.uniform(-5.0, 5.0)),
                )
            else:
                raise ValueError(f"Unknown demonstration profile: {profile}")
            return LanguagePickPlaceScenario(TASKS[index % len(TASKS)]), parameters
        if normalized == "peg-in-hole":
            if profile == "nominal":
                parameters = PegParameters()
            elif profile == "broad":
                parameters = PegParameters(
                    peg_mass=float(rng.uniform(0.05, 0.13)),
                    contact_friction=float(rng.uniform(0.25, 0.75)),
                    hole_clearance_mm=float(rng.uniform(1.0, 3.5)),
                    perception_offset_x=float(rng.uniform(-0.004, 0.004)),
                    perception_offset_y=float(rng.uniform(-0.004, 0.004)),
                    peg_tilt_deg=float(rng.uniform(-1.5, 1.5)),
                    actuator_strength=float(rng.uniform(0.85, 1.15)),
                )
            elif profile == "targeted":
                parameters = PegParameters(
                    hole_clearance_mm=float(rng.uniform(0.8, 2.2)),
                    perception_offset_x=float(rng.uniform(-0.003, 0.003)),
                    perception_offset_y=float(rng.uniform(-0.003, 0.003)),
                    peg_tilt_deg=float(rng.uniform(-1.0, 1.0)),
                )
            else:
                raise ValueError(f"Unknown demonstration profile: {profile}")
            return PegInHoleScenario(), parameters
        raise ValueError(f"Unsupported demonstration scenario: {scenario_name}")

    return factory


def generate_lerobot_dataset(
    output_root: str | Path,
    *,
    repo_id: str = "local/reality-gap-vla",
    scenario_name: str = "language-pick-place",
    episodes: int = 8,
    seed: int = 31,
    simulation: SimulationConfig | None = None,
    dataset_fps: int = 10,
    camera_width: int = 256,
    camera_height: int = 256,
    use_videos: bool = True,
    profile: str = "nominal",
    episode_factory: Callable[[int, int], tuple[Scenario, Any]] | None = None,
) -> Path:
    """Generate a standards-compliant LeRobotDataset v3 for Qualia training."""

    if episodes < 1:
        raise ValueError("episodes must be positive")
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError("Install the 'vla' extra to generate LeRobot datasets") from exc

    output_root = Path(output_root)
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Dataset output must be empty: {output_root}")
    if output_root.exists():
        output_root.rmdir()
    output_root.parent.mkdir(parents=True, exist_ok=True)
    simulation = simulation or SimulationConfig(render_fps=dataset_fps, width=camera_width, height=camera_height)
    factory = episode_factory or _default_episode_factory(scenario_name, simulation, profile)
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=dataset_fps,
        root=output_root,
        robot_type="mujoco_cartesian",
        features=lerobot_features(camera_width, camera_height, use_videos=use_videos),
        use_videos=use_videos,
        vcodec="h264",
        image_writer_threads=2,
    )
    manifest: dict[str, Any] = {
        "schema": "LeRobotDataset-v3.0",
        "repo_id": repo_id,
        "scenario": scenario_name,
        "profile": profile,
        "seed": seed,
        "requested_episodes": episodes,
        "episodes": [],
    }
    accepted = 0
    attempts = 0
    try:
        while accepted < episodes:
            if attempts >= episodes * 4:
                raise RuntimeError("Expert failed too often while generating demonstrations")
            episode_seed = seed + attempts
            scenario, parameters = factory(accepted, episode_seed)
            episode = collect_expert_episode(
                scenario,
                parameters,
                simulation,
                seed=episode_seed,
                episode_id=accepted,
                dataset_fps=dataset_fps,
                camera_width=camera_width,
                camera_height=camera_height,
            )
            attempts += 1
            if not episode.result.success:
                continue
            for item in episode.frames:
                frame = item.observation.as_lerobot_observation()
                frame["action"] = item.action.astype(np.float32)
                frame["task"] = episode.instruction
                dataset.add_frame(frame)
            dataset.save_episode(parallel_encoding=False)
            manifest["episodes"].append({
                "episode_index": accepted,
                "seed": episode_seed,
                "task": episode.instruction,
                "frames": len(episode.frames),
                "parameters": episode.result.parameters,
                "result": episode.result.failure_mode,
            })
            accepted += 1
    finally:
        dataset.finalize()

    manifest["attempts"] = attempts
    (output_root / "generation_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return output_root
