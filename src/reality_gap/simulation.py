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
from .model import build_mjcf
from .policy import ScriptedPickPlacePolicy, TARGET_XY


@dataclass
class RolloutResult:
    episode_id: int
    seed: int
    success: bool
    failure_mode: str
    final_object_x: float
    final_object_y: float
    final_object_z: float
    placement_error_m: float
    max_object_z: float
    first_contact_s: float | None
    dropped_after_lift: bool
    duration_s: float
    parameters: dict[str, float] = field(default_factory=dict)
    video_path: str | None = None

    def as_record(self) -> dict[str, Any]:
        record = asdict(self)
        parameters = record.pop("parameters")
        record.update(parameters)
        return record


def _geom_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    object_id = model.geom("object_geom").id
    finger_ids = {model.geom("finger_left_geom").id, model.geom("finger_right_geom").id}
    for index in range(data.ncon):
        contact = data.contact[index]
        pair = {int(contact.geom1), int(contact.geom2)}
        if object_id in pair and pair.intersection(finger_ids):
            return True
    return False


def _classify_failure(
    success: bool,
    first_contact_s: float | None,
    max_object_z: float,
    dropped_after_lift: bool,
    placement_error: float,
) -> str:
    if success:
        return "success"
    if first_contact_s is None:
        return "perception_miss"
    if max_object_z < 0.085:
        return "grasp_failed"
    if dropped_after_lift:
        return "object_slip"
    if placement_error >= 0.06:
        return "placement_miss"
    return "unstable_placement"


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


def run_episode(
    params: GapParameters,
    sim: SimulationConfig | None = None,
    *,
    seed: int = 0,
    episode_id: int = 0,
    video_path: str | Path | None = None,
    camera: str = "overview",
) -> RolloutResult:
    """Run one deterministic episode, optionally rendering it to MP4."""

    sim = sim or SimulationConfig()
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_string(build_mjcf(params))
    data = mujoco.MjData(model)
    object_joint = model.joint("object_free")
    qadr = int(object_joint.qposadr[0])
    initial_xy = np.array([-0.14, -0.04]) + rng.uniform(-0.012, 0.012, size=2)
    data.qpos[qadr : qadr + 2] = initial_xy
    data.qpos[qadr + 3 : qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    policy = ScriptedPickPlacePolicy(params, initial_xy, sim.control_dt)
    # Begin settled above the perceived pick point. This prevents initialization
    # transients from becoming an accidental, unmodelled source of failure.
    data.qpos[int(model.joint("slide_x").qposadr[0])] = policy.pick_xy[0]
    data.qpos[int(model.joint("slide_y").qposadr[0])] = policy.pick_xy[1]
    data.qpos[int(model.joint("slide_z").qposadr[0])] = -0.135
    mujoco.mj_forward(model, data)
    substeps = max(1, int(round(sim.control_dt / model.opt.timestep)))
    total_steps = int(round(sim.episode_seconds / sim.control_dt))
    render_interval = max(1, int(round(1.0 / (sim.render_fps * sim.control_dt))))
    renderer = _make_renderer(model, sim.height, sim.width) if video_path else None
    writer = None
    resolved_video: str | None = None
    if video_path:
        output = Path(video_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(output, fps=sim.render_fps, codec="libx264", quality=7, macro_block_size=1)
        resolved_video = str(output)

    first_contact_s: float | None = None
    max_object_z = float(data.qpos[qadr + 2])
    was_lifted = False
    dropped_after_lift = False
    last_stage = "warmup"
    try:
        for step in range(total_steps):
            time_s = step * sim.control_dt
            command = policy.command(time_s)
            last_stage = command.stage
            data.ctrl[:] = command.controls()
            for _ in range(substeps):
                mujoco.mj_step(model, data)
                if _geom_contacts(model, data) and first_contact_s is None:
                    first_contact_s = float(data.time)
            object_z = float(data.qpos[qadr + 2])
            max_object_z = max(max_object_z, object_z)
            if object_z > 0.105:
                was_lifted = True
            if was_lifted and object_z < 0.065 and time_s < 3.65:
                dropped_after_lift = True

            if writer is not None and renderer is not None and step % render_interval == 0:
                renderer.update_scene(data, camera=camera)
                frame = renderer.render()
                object_xy = data.qpos[qadr : qadr + 2]
                lines = [
                    f"Reality Gap Profiler  |  episode {episode_id:04d}",
                    f"t={time_s:4.2f}s  stage={last_stage}",
                    f"mass={params.object_mass:.3f}kg  grip friction={params.gripper_friction:.2f}",
                    f"camera yaw={params.camera_yaw_deg:+.1f}deg  latency={params.latency_ms:.0f}ms",
                    f"object=({object_xy[0]:+.3f}, {object_xy[1]:+.3f}, {object_z:.3f})",
                ]
                writer.append_data(_overlay_frame(frame, lines))
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    final_xyz = np.array(data.qpos[qadr : qadr + 3], dtype=float)
    placement_error = float(np.linalg.norm(final_xyz[:2] - TARGET_XY))
    object_half_height = 0.020 * params.object_size_scale
    resting_height = 0.03 + object_half_height
    success = bool(placement_error < 0.055 and final_xyz[2] < resting_height + 0.025)
    failure_mode = _classify_failure(success, first_contact_s, max_object_z, dropped_after_lift, placement_error)
    return RolloutResult(
        episode_id=episode_id,
        seed=seed,
        success=success,
        failure_mode=failure_mode,
        final_object_x=float(final_xyz[0]),
        final_object_y=float(final_xyz[1]),
        final_object_z=float(final_xyz[2]),
        placement_error_m=placement_error,
        max_object_z=max_object_z,
        first_contact_s=first_contact_s,
        dropped_after_lift=dropped_after_lift,
        duration_s=float(data.time),
        parameters=params.as_dict(),
        video_path=resolved_video,
    )
