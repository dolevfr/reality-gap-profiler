from __future__ import annotations

from dataclasses import replace
import mujoco
import numpy as np

from ..config import GapParameters
from ..model import build_mjcf
from ..policy import ScriptedPickPlacePolicy, TARGET_XY
from .base import Scenario, ScenarioEvaluation, ScenarioRuntime


class PickPlaceScenario(Scenario):
    name = "pick-place"
    default_camera = "overview"

    def build_mjcf(self, parameters: GapParameters) -> str:
        return build_mjcf(parameters)

    def controls_from_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=float)
        if action.shape != (4,):
            raise ValueError(f"Expected a 4D canonical action, got {action.shape}")
        x, y, z, grip = action
        return np.asarray([x, y, z, grip, grip], dtype=float)

    def observation_state(self, model, data, runtime) -> np.ndarray:
        state = super().observation_state(model, data, runtime)
        left = float(data.qpos[int(model.joint("finger_left_joint").qposadr[0])])
        right = float(data.qpos[int(model.joint("finger_right_joint").qposadr[0])])
        state[3] = 0.5 * (left + right)
        return state

    def prepare_policy_episode(self, model, data, runtime) -> None:
        super().prepare_policy_episode(model, data, runtime)
        data.qpos[int(model.joint("finger_left_joint").qposadr[0])] = 0.0
        data.qpos[int(model.joint("finger_right_joint").qposadr[0])] = 0.0
        mujoco.mj_forward(model, data)

    def initialize(self, model, data, parameters, rng, control_dt) -> ScenarioRuntime:
        qadr = int(model.joint("object_free").qposadr[0])
        initial_xy = np.array([-0.14, -0.04]) + rng.uniform(-0.012, 0.012, size=2)
        data.qpos[qadr : qadr + 2] = initial_xy
        data.qpos[qadr + 3 : qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        policy = ScriptedPickPlacePolicy(parameters, initial_xy, control_dt)
        data.qpos[int(model.joint("slide_x").qposadr[0])] = policy.pick_xy[0]
        data.qpos[int(model.joint("slide_y").qposadr[0])] = policy.pick_xy[1]
        data.qpos[int(model.joint("slide_z").qposadr[0])] = -0.135
        mujoco.mj_forward(model, data)
        return ScenarioRuntime(policy, {
            "actual_object_xy": initial_xy,
            "object_qadr": qadr,
            "first_contact_s": None,
            "max_object_z": float(data.qpos[qadr + 2]),
            "was_lifted": False,
            "dropped_after_lift": False,
            "instruction": "Pick up the orange cube and place it in the green bin.",
        })

    def demonstration_policy(self, model, data, runtime, parameters, control_dt):
        oracle_parameters = replace(
            parameters,
            camera_yaw_deg=0.0,
            camera_offset_x=0.0,
            camera_offset_y=0.0,
            latency_ms=0.0,
        )
        return ScriptedPickPlacePolicy(
            oracle_parameters,
            runtime.state["actual_object_xy"],
            control_dt,
            grip_command=0.017,
        )

    def _gripper_contact(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        object_id = model.geom("object_geom").id
        finger_ids = {model.geom("finger_left_geom").id, model.geom("finger_right_geom").id}
        for index in range(data.ncon):
            pair = {int(data.contact[index].geom1), int(data.contact[index].geom2)}
            if object_id in pair and pair.intersection(finger_ids):
                return True
        return False

    def after_substep(self, model, data, runtime, time_s) -> None:
        if runtime.state["first_contact_s"] is None and self._gripper_contact(model, data):
            runtime.state["first_contact_s"] = float(data.time)

    def after_control_step(self, model, data, runtime, time_s) -> None:
        qadr = runtime.state["object_qadr"]
        object_z = float(data.qpos[qadr + 2])
        runtime.state["max_object_z"] = max(runtime.state["max_object_z"], object_z)
        if object_z > 0.105:
            runtime.state["was_lifted"] = True
        if runtime.state["was_lifted"] and object_z < 0.065 and time_s < 3.65:
            runtime.state["dropped_after_lift"] = True

    def overlay_lines(self, model, data, runtime, parameters, episode_id, time_s, stage) -> list[str]:
        qadr = runtime.state["object_qadr"]
        xyz = data.qpos[qadr : qadr + 3]
        return [
            f"Reality Gap Profiler  |  pick-place  |  {episode_id:04d}",
            f"t={time_s:4.2f}s  stage={stage}",
            f"mass={parameters.object_mass:.3f}kg  grip friction={parameters.gripper_friction:.2f}",
            f"camera yaw={parameters.camera_yaw_deg:+.1f}deg  latency={parameters.latency_ms:.0f}ms",
            f"object=({xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:.3f})",
        ]

    def evaluate(self, model, data, runtime, parameters) -> ScenarioEvaluation:
        qadr = runtime.state["object_qadr"]
        final_xyz = np.array(data.qpos[qadr : qadr + 3], dtype=float)
        placement_error = float(np.linalg.norm(final_xyz[:2] - TARGET_XY))
        resting_height = 0.03 + 0.020 * parameters.object_size_scale
        success = bool(placement_error < 0.055 and final_xyz[2] < resting_height + 0.025)
        first_contact = runtime.state["first_contact_s"]
        max_z = runtime.state["max_object_z"]
        dropped = runtime.state["dropped_after_lift"]
        if success:
            mode = "success"
        elif first_contact is None:
            mode = "perception_miss"
        elif max_z < 0.085:
            mode = "grasp_failed"
        elif dropped:
            mode = "object_slip"
        elif placement_error >= 0.06:
            mode = "placement_miss"
        else:
            mode = "unstable_placement"
        return ScenarioEvaluation(success, mode, {
            "final_object_x": float(final_xyz[0]),
            "final_object_y": float(final_xyz[1]),
            "final_object_z": float(final_xyz[2]),
            "placement_error_m": placement_error,
            "max_object_z": float(max_z),
            "first_contact_s": first_contact,
            "dropped_after_lift": bool(dropped),
        })
