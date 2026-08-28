from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, fields, replace
import math
from typing import Any, Mapping

import mujoco
import numpy as np

from .base import Scenario, ScenarioEvaluation, ScenarioRuntime


@dataclass(frozen=True)
class PegParameters:
    peg_mass: float = 0.080
    contact_friction: float = 0.45
    hole_clearance_mm: float = 2.0
    perception_offset_x: float = 0.0
    perception_offset_y: float = 0.0
    peg_tilt_deg: float = 0.0
    latency_ms: float = 0.0
    actuator_strength: float = 1.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "PegParameters":
        allowed = {item.name for item in fields(cls)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown peg parameter(s): {', '.join(sorted(unknown))}")
        return cls(**{key: float(value) for key, value in values.items()})


@dataclass(frozen=True)
class InsertionCommand:
    x: float
    y: float
    z: float
    stage: str

    def controls(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)

    def action(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z, 0.0125], dtype=np.float32)


class StagedInsertionPolicy:
    """Smooth classical align-approach-insert controller."""

    def __init__(self, target_xy: np.ndarray, parameters: PegParameters, control_dt: float):
        self.target_xy = np.asarray(target_xy, dtype=float)
        delay = max(0, int(round(parameters.latency_ms / (1000.0 * control_dt))))
        initial = InsertionCommand(float(target_xy[0]), float(target_xy[1]), -0.10, "warmup")
        self._queue: deque[InsertionCommand] = deque([initial] * delay)

    @staticmethod
    def _smooth(value: float) -> float:
        value = float(np.clip(value, 0.0, 1.0))
        return value * value * (3.0 - 2.0 * value)

    def desired(self, time_s: float) -> InsertionCommand:
        if time_s <= 0.60:
            stage, z = "align", -0.10
        elif time_s <= 1.35:
            stage = "approach"
            z = -0.10 - 0.055 * self._smooth((time_s - 0.60) / 0.75)
        elif time_s <= 2.65:
            stage = "insert"
            z = -0.155 - 0.070 * self._smooth((time_s - 1.35) / 1.30)
        else:
            stage, z = "hold", -0.225
        return InsertionCommand(float(self.target_xy[0]), float(self.target_xy[1]), z, stage)

    def command(self, time_s: float) -> InsertionCommand:
        self._queue.append(self.desired(time_s))
        return self._queue.popleft()


def build_peg_mjcf(parameters: PegParameters) -> str:
    peg_radius = 0.012
    gap = peg_radius + max(0.0002, parameters.hole_clearance_mm / 1000.0)
    outer = 0.070
    side = (outer - gap) / 2.0
    side_center = (outer + gap) / 2.0
    tilt = math.radians(parameters.peg_tilt_deg)
    quat = f"{math.cos(tilt / 2):.8f} 0 {math.sin(tilt / 2):.8f} 0"
    strength = parameters.actuator_strength
    return f"""
<mujoco model="peg_in_hole">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.75 0.75 0.75" specular="0.2 0.2 0.2"/></visual>
  <default><joint damping="13" armature="0.03"/><geom condim="4" solref="0.004 1" solimp="0.95 0.99 0.002"/></default>
  <asset>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.11 0.13 0.16" rgb2="0.17 0.19 0.23" width="512" height="512"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="3 3" reflectance="0.1"/>
    <material name="robot" rgba="0.10 0.42 0.70 1" specular="0.55" shininess="0.5"/>
    <material name="steel" rgba="0.72 0.77 0.82 1" specular="0.8" shininess="0.8"/>
    <material name="fixture" rgba="0.12 0.68 0.48 1" specular="0.25" shininess="0.25"/>
  </asset>
  <worldbody>
    <light pos="0 -0.3 1.2" dir="0 0.2 -1" directional="true" castshadow="true"/>
    <geom type="plane" size="2 2 0.1" material="floor_mat"/>
    <geom name="table" type="box" pos="0 0 0.015" size="0.35 0.30 0.015" rgba="0.55 0.58 0.62 1"/>
    <body name="fixture" pos="0.04 0.02 0">
      <geom name="wall_left" type="box" pos="{-side_center:.6f} 0 0.075" size="{side:.6f} {outer:.6f} 0.045" material="fixture" friction="{parameters.contact_friction:.6f} 0.01 0.002"/>
      <geom name="wall_right" type="box" pos="{side_center:.6f} 0 0.075" size="{side:.6f} {outer:.6f} 0.045" material="fixture" friction="{parameters.contact_friction:.6f} 0.01 0.002"/>
      <geom name="wall_front" type="box" pos="0 {-side_center:.6f} 0.075" size="{gap:.6f} {side:.6f} 0.045" material="fixture" friction="{parameters.contact_friction:.6f} 0.01 0.002"/>
      <geom name="wall_back" type="box" pos="0 {side_center:.6f} 0.075" size="{gap:.6f} {side:.6f} 0.045" material="fixture" friction="{parameters.contact_friction:.6f} 0.01 0.002"/>
      <site name="hole_center" pos="0 0 0.12" size="{gap:.6f}" rgba="0.05 0.95 0.55 0.30" type="cylinder"/>
    </body>
    <body name="gantry" pos="0 0 0.48">
      <geom type="box" size="0.30 0.022 0.022" rgba="0.09 0.12 0.16 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="-0.28 0 -0.22" size="0.022 0.022 0.22" rgba="0.09 0.12 0.16 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.28 0 -0.22" size="0.022 0.022 0.22" rgba="0.09 0.12 0.16 1" contype="0" conaffinity="0"/>
    </body>
    <body name="tool" pos="0 0 0.45">
      <joint name="slide_x" type="slide" axis="1 0 0" range="-0.24 0.24"/>
      <joint name="slide_y" type="slide" axis="0 1 0" range="-0.20 0.20"/>
      <joint name="slide_z" type="slide" axis="0 0 1" range="-0.28 0"/>
      <geom type="box" size="0.043 0.043 0.035" material="robot" mass="1.1" contype="0" conaffinity="0"/>
      <camera name="wrist" pos="0 -0.065 -0.020" xyaxes="1 0 0 0 0.75 0.66" fovy="68"/>
      <body name="peg" pos="0 0 -0.10" quat="{quat}">
        <geom name="peg_geom" type="cylinder" size="{peg_radius:.6f} 0.070" mass="{parameters.peg_mass:.6f}" material="steel" priority="1" friction="{parameters.contact_friction:.6f} 0.01 0.002"/>
        <site name="peg_tip" pos="0 0 -0.070" size="0.005" rgba="1 0.22 0.12 1"/>
      </body>
    </body>
    <camera name="overview" pos="0.55 -0.64 0.50" xyaxes="0.76 0.65 0 -0.35 0.41 0.84" fovy="46"/>
    <body name="scene_camera_mount" pos="{parameters.perception_offset_x:.6f} {parameters.perception_offset_y:.6f} 0">
      <camera name="scene" pos="0 -0.61 0.43" xyaxes="1 0 0 0 0.58 0.82" fovy="50"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="slide_x" kp="{900 * strength:.3f}" ctrlrange="-0.24 0.24" forcelimited="true" forcerange="-240 240"/>
    <position joint="slide_y" kp="{900 * strength:.3f}" ctrlrange="-0.20 0.20" forcelimited="true" forcerange="-240 240"/>
    <position joint="slide_z" kp="{850 * strength:.3f}" ctrlrange="-0.28 0" forcelimited="true" forcerange="-180 180"/>
  </actuator>
</mujoco>
""".strip()


class PegInHoleScenario(Scenario):
    name = "peg-in-hole"
    default_camera = "overview"
    _WALL_NAMES = ("wall_left", "wall_right", "wall_front", "wall_back")

    def build_mjcf(self, parameters: PegParameters) -> str:
        return build_peg_mjcf(parameters)

    def controls_from_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=float)
        if action.shape != (4,):
            raise ValueError(f"Expected a 4D canonical action, got {action.shape}")
        return action[:3]

    def observation_state(self, model, data, runtime) -> np.ndarray:
        state = super().observation_state(model, data, runtime)
        state[3] = 0.0125
        return state

    def prepare_policy_episode(self, model, data, runtime) -> None:
        super().prepare_policy_episode(model, data, runtime)
        data.qpos[int(model.joint("slide_z").qposadr[0])] = -0.10
        mujoco.mj_forward(model, data)

    def initialize(self, model, data, parameters, rng, control_dt) -> ScenarioRuntime:
        hole_xy = np.array([0.04, 0.02]) + rng.uniform(-0.0025, 0.0025, size=2)
        fixture_body = model.body("fixture").id
        model.body_pos[fixture_body, :2] = hole_xy
        perceived = hole_xy + np.array([parameters.perception_offset_x, parameters.perception_offset_y])
        policy = StagedInsertionPolicy(perceived, parameters, control_dt)
        data.qpos[int(model.joint("slide_x").qposadr[0])] = perceived[0]
        data.qpos[int(model.joint("slide_y").qposadr[0])] = perceived[1]
        data.qpos[int(model.joint("slide_z").qposadr[0])] = -0.10
        mujoco.mj_forward(model, data)
        tip_z = float(data.site_xpos[model.site("peg_tip").id, 2])
        return ScenarioRuntime(policy, {
            "hole_xy": hole_xy,
            "first_contact_s": None,
            "max_contact_force_n": 0.0,
            "min_tip_z": tip_z,
            "contact_count": 0,
            "instruction": "Insert the steel peg into the green socket.",
        })

    def demonstration_policy(self, model, data, runtime, parameters, control_dt):
        oracle_parameters = replace(
            parameters,
            perception_offset_x=0.0,
            perception_offset_y=0.0,
            latency_ms=0.0,
        )
        return StagedInsertionPolicy(runtime.state["hole_xy"], oracle_parameters, control_dt)

    def _wall_contacts(self, model, data):
        peg_id = model.geom("peg_geom").id
        wall_ids = {model.geom(name).id for name in self._WALL_NAMES}
        for index in range(data.ncon):
            contact = data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if peg_id in pair and pair.intersection(wall_ids):
                yield index

    def after_substep(self, model, data, runtime, time_s) -> None:
        for index in self._wall_contacts(model, data):
            if runtime.state["first_contact_s"] is None:
                runtime.state["first_contact_s"] = float(data.time)
            force = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(model, data, index, force)
            runtime.state["max_contact_force_n"] = max(runtime.state["max_contact_force_n"], float(np.linalg.norm(force[:3])))
            runtime.state["contact_count"] += 1

    def after_control_step(self, model, data, runtime, time_s) -> None:
        tip_z = float(data.site_xpos[model.site("peg_tip").id, 2])
        runtime.state["min_tip_z"] = min(runtime.state["min_tip_z"], tip_z)

    def overlay_lines(self, model, data, runtime, parameters, episode_id, time_s, stage) -> list[str]:
        tip = data.site_xpos[model.site("peg_tip").id]
        error = np.linalg.norm(data.xpos[model.body("peg").id, :2] - runtime.state["hole_xy"])
        return [
            f"Reality Gap Profiler  |  peg-in-hole  |  {episode_id:04d}",
            f"t={time_s:4.2f}s  stage={stage}",
            f"clearance={parameters.hole_clearance_mm:.2f}mm  offset={error * 1000:.2f}mm",
            f"friction={parameters.contact_friction:.2f}  latency={parameters.latency_ms:.0f}ms",
            f"tip z={tip[2]:.3f}m  peak force={runtime.state['max_contact_force_n']:.1f}N",
        ]

    def evaluate(self, model, data, runtime, parameters) -> ScenarioEvaluation:
        peg_xy = np.array(data.xpos[model.body("peg").id, :2], dtype=float)
        alignment_error = float(np.linalg.norm(peg_xy - runtime.state["hole_xy"]))
        min_tip_z = float(runtime.state["min_tip_z"])
        depth = max(0.0, 0.12 - min_tip_z)
        clearance = max(0.0002, parameters.hole_clearance_mm / 1000.0)
        max_force = float(runtime.state["max_contact_force_n"])
        success = bool(depth > 0.052 and alignment_error < clearance * 0.95)
        if success and max_force > 120.0:
            success, mode = False, "excessive_force"
        elif success:
            mode = "success"
        elif runtime.state["first_contact_s"] is not None and depth < 0.025:
            mode = "jammed"
        elif depth >= 0.025:
            mode = "partial_insertion"
        else:
            mode = "alignment_miss"
        return ScenarioEvaluation(success, mode, {
            "insertion_depth_m": depth,
            "alignment_error_m": alignment_error,
            "min_tip_z": min_tip_z,
            "max_contact_force_n": max_force,
            "first_contact_s": runtime.state["first_contact_s"],
            "contact_count": float(runtime.state["contact_count"]),
        })


def load_peg_config(path: str) -> tuple[Any, PegParameters]:
    """Load peg parameters while reusing the shared simulation settings."""

    from pathlib import Path

    import yaml

    from ..config import SimulationConfig

    with Path(path).open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    simulation_values = values.get("simulation", {})
    nominal_values = values.get("nominal", {})
    if not isinstance(simulation_values, Mapping) or not isinstance(nominal_values, Mapping):
        raise ValueError("Peg config sections must be mappings")
    simulation = SimulationConfig(**simulation_values)
    if simulation.control_dt <= 0 or simulation.episode_seconds <= 0 or simulation.render_fps <= 0:
        raise ValueError("Peg simulation timing values must be positive")
    return simulation, PegParameters.from_mapping(nominal_values)
