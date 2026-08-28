from __future__ import annotations

from dataclasses import dataclass, replace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from ..config import GapParameters
from ..model import build_mjcf
from ..policy import ScriptedPickPlacePolicy
from .pick_place import PickPlaceScenario
from .base import ScenarioEvaluation, ScenarioRuntime


GREEN_TARGET = np.array([0.22, 0.12], dtype=float)
BLUE_TARGET = np.array([0.22, -0.12], dtype=float)


@dataclass(frozen=True)
class LanguagePickTask:
    object_color: str
    target_color: str

    @property
    def instruction(self) -> str:
        return f"Pick up the {self.object_color} cube and place it in the {self.target_color} bin."

    @property
    def target_xy(self) -> np.ndarray:
        return GREEN_TARGET.copy() if self.target_color == "green" else BLUE_TARGET.copy()


TASKS = tuple(
    LanguagePickTask(object_color, target_color)
    for object_color in ("orange", "blue")
    for target_color in ("green", "blue")
)


def _add_blue_bin(worldbody: ET.Element) -> None:
    ET.SubElement(
        worldbody,
        "geom",
        name="blue_target_pad",
        type="cylinder",
        pos="0.22 -0.12 0.033",
        size="0.065 0.003",
        material="target_blue",
        contype="0",
        conaffinity="0",
    )
    wall_specs = (
        ("blue_wall_back", "0.22 -0.06 0.055", "0.07 0.008 0.025"),
        ("blue_wall_front", "0.22 -0.18 0.055", "0.07 0.008 0.025"),
        ("blue_wall_right", "0.28 -0.12 0.055", "0.008 0.052 0.025"),
        ("blue_wall_left", "0.16 -0.12 0.055", "0.008 0.052 0.025"),
    )
    for name, pos, size in wall_specs:
        ET.SubElement(
            worldbody,
            "geom",
            name=name,
            type="box",
            pos=pos,
            size=size,
            rgba="0.12 0.38 0.92 0.72",
        )


def build_language_mjcf(parameters: GapParameters) -> str:
    """Extend the original workcell with a distractor cube and a second bin."""

    root = ET.fromstring(build_mjcf(parameters))
    asset = root.find("asset")
    worldbody = root.find("worldbody")
    assert asset is not None and worldbody is not None
    ET.SubElement(
        asset,
        "material",
        name="object_blue",
        rgba="0.10 0.36 0.95 1",
        specular="0.25",
        shininess="0.3",
    )
    ET.SubElement(
        asset,
        "material",
        name="target_blue",
        rgba="0.10 0.38 0.95 0.38",
        emission="0.15",
    )
    _add_blue_bin(worldbody)

    size = 0.020 * parameters.object_size_scale
    blue = ET.SubElement(worldbody, "body", name="blue_object", pos=f"-0.06 0.06 {0.031 + size:.6f}")
    ET.SubElement(blue, "freejoint", name="blue_object_free")
    ET.SubElement(
        blue,
        "geom",
        name="blue_object_geom",
        type="box",
        size=f"{size:.6f} {size:.6f} {size:.6f}",
        mass=f"{parameters.object_mass:.6f}",
        material="object_blue",
        friction=f"{parameters.object_friction:.6f} 0.012 0.002",
    )
    ET.SubElement(blue, "site", name="blue_object_site", size="0.006", rgba="1 1 1 1")
    return ET.tostring(root, encoding="unicode")


class LanguagePickPlaceScenario(PickPlaceScenario):
    """A two-object/two-bin task in which language selects the goal."""

    name = "language-pick-place"

    def __init__(self, task: LanguagePickTask | None = None):
        self.requested_task = task

    def build_mjcf(self, parameters: GapParameters) -> str:
        return build_language_mjcf(parameters)

    @staticmethod
    def _set_free_body(model, data, joint_name: str, xy: np.ndarray) -> int:
        qadr = int(model.joint(joint_name).qposadr[0])
        data.qpos[qadr : qadr + 2] = xy
        data.qpos[qadr + 3 : qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        return qadr

    def initialize(self, model, data, parameters, rng, control_dt) -> ScenarioRuntime:
        task = self.requested_task or TASKS[int(rng.integers(0, len(TASKS)))]
        orange_xy = np.array([-0.15, -0.055]) + rng.uniform(-0.014, 0.014, size=2)
        blue_xy = np.array([-0.07, 0.070]) + rng.uniform(-0.014, 0.014, size=2)
        orange_qadr = self._set_free_body(model, data, "object_free", orange_xy)
        blue_qadr = self._set_free_body(model, data, "blue_object_free", blue_xy)
        selected_xy = orange_xy if task.object_color == "orange" else blue_xy
        selected_qadr = orange_qadr if task.object_color == "orange" else blue_qadr
        selected_geom = "object_geom" if task.object_color == "orange" else "blue_object_geom"
        policy = ScriptedPickPlacePolicy(
            parameters,
            selected_xy,
            control_dt,
            target_xy=task.target_xy,
        )
        data.qpos[int(model.joint("slide_x").qposadr[0])] = policy.pick_xy[0]
        data.qpos[int(model.joint("slide_y").qposadr[0])] = policy.pick_xy[1]
        data.qpos[int(model.joint("slide_z").qposadr[0])] = -0.135
        mujoco.mj_forward(model, data)
        return ScenarioRuntime(policy, {
            "task": task,
            "actual_object_xy": selected_xy,
            "instruction": task.instruction,
            "object_qadr": selected_qadr,
            "selected_geom": selected_geom,
            "target_xy": task.target_xy,
            "first_contact_s": None,
            "max_object_z": float(data.qpos[selected_qadr + 2]),
            "was_lifted": False,
            "dropped_after_lift": False,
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
            target_xy=runtime.state["target_xy"],
            grip_command=0.017,
        )

    def _gripper_contact(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        # This override is unused because contact selection depends on runtime.
        raise RuntimeError("Use _selected_gripper_contact")

    @staticmethod
    def _selected_gripper_contact(model, data, runtime) -> bool:
        object_id = model.geom(runtime.state["selected_geom"]).id
        finger_ids = {model.geom("finger_left_geom").id, model.geom("finger_right_geom").id}
        for index in range(data.ncon):
            pair = {int(data.contact[index].geom1), int(data.contact[index].geom2)}
            if object_id in pair and pair.intersection(finger_ids):
                return True
        return False

    def after_substep(self, model, data, runtime, time_s) -> None:
        if runtime.state["first_contact_s"] is None and self._selected_gripper_contact(model, data, runtime):
            runtime.state["first_contact_s"] = float(data.time)

    def evaluate(self, model, data, runtime, parameters) -> ScenarioEvaluation:
        qadr = runtime.state["object_qadr"]
        final_xyz = np.asarray(data.qpos[qadr : qadr + 3], dtype=float)
        placement_error = float(np.linalg.norm(final_xyz[:2] - runtime.state["target_xy"]))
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
        task = runtime.state["task"]
        return ScenarioEvaluation(success, mode, {
            "final_object_x": float(final_xyz[0]),
            "final_object_y": float(final_xyz[1]),
            "final_object_z": float(final_xyz[2]),
            "placement_error_m": placement_error,
            "max_object_z": float(max_z),
            "first_contact_s": first_contact,
            "dropped_after_lift": bool(dropped),
            "task_object": task.object_color,
            "task_target": task.target_color,
        })

    def overlay_lines(self, model, data, runtime, parameters, episode_id, time_s, stage) -> list[str]:
        task = runtime.state["task"]
        qadr = runtime.state["object_qadr"]
        xyz = data.qpos[qadr : qadr + 3]
        return [
            f"VLA Reality Gap Lab  |  language pick-place  |  {episode_id:04d}",
            f'prompt="{task.object_color} cube -> {task.target_color} bin"',
            f"t={time_s:4.2f}s  stage={stage}",
            f"selected object=({xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:.3f})",
        ]
