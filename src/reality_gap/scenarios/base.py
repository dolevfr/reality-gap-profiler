from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol

import mujoco
import numpy as np


class ScenarioPolicy(Protocol):
    def command(self, time_s: float) -> Any:
        """Return an object exposing controls() and stage."""


@dataclass
class ScenarioRuntime:
    """Mutable state owned by one scenario rollout."""

    policy: ScenarioPolicy
    state: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioEvaluation:
    success: bool
    failure_mode: str
    metrics: dict[str, Any]


class Scenario(ABC):
    """Contract implemented by every Reality Gap Profiler task."""

    name: str
    default_camera: str = "overview"
    policy_cameras: tuple[str, ...] = ("scene", "wrist")

    @abstractmethod
    def build_mjcf(self, parameters: Any) -> str:
        pass

    @abstractmethod
    def initialize(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        parameters: Any,
        rng: np.random.Generator,
        control_dt: float,
    ) -> ScenarioRuntime:
        pass

    def after_substep(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        runtime: ScenarioRuntime,
        time_s: float,
    ) -> None:
        pass

    def after_control_step(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        runtime: ScenarioRuntime,
        time_s: float,
    ) -> None:
        pass

    def observation_state(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        runtime: ScenarioRuntime,
    ) -> np.ndarray:
        """Return the canonical [x, y, z, grip] state exposed to learned policies."""

        joint_names = ("slide_x", "slide_y", "slide_z")
        xyz = [float(data.qpos[int(model.joint(name).qposadr[0])]) for name in joint_names]
        return np.asarray([*xyz, 0.0], dtype=np.float32)

    def command_action(self, command: Any) -> np.ndarray:
        """Convert a scenario expert command into canonical VLA action space."""

        if hasattr(command, "action"):
            action = command.action()
        else:
            controls = np.asarray(command.controls(), dtype=np.float32)
            action = controls[:4]
        return np.asarray(action, dtype=np.float32)

    @abstractmethod
    def controls_from_action(self, action: np.ndarray) -> np.ndarray:
        """Map canonical [x, y, z, grip] actions to MuJoCo controls."""

    def instruction(self, runtime: ScenarioRuntime) -> str:
        return str(runtime.state.get("instruction", self.name.replace("-", " ")))

    def prepare_policy_episode(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        runtime: ScenarioRuntime,
    ) -> None:
        """Put the robot in a task-independent home pose for learning/evaluation."""

        data.qpos[int(model.joint("slide_x").qposadr[0])] = 0.0
        data.qpos[int(model.joint("slide_y").qposadr[0])] = 0.0
        data.qpos[int(model.joint("slide_z").qposadr[0])] = -0.12
        mujoco.mj_forward(model, data)

    def demonstration_policy(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        runtime: ScenarioRuntime,
        parameters: Any,
        control_dt: float,
    ) -> ScenarioPolicy:
        """Return the oracle/teleoperation stand-in used to create demonstrations."""

        return runtime.policy

    @abstractmethod
    def overlay_lines(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        runtime: ScenarioRuntime,
        parameters: Any,
        episode_id: int,
        time_s: float,
        stage: str,
    ) -> list[str]:
        pass

    @abstractmethod
    def evaluate(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        runtime: ScenarioRuntime,
        parameters: Any,
    ) -> ScenarioEvaluation:
        pass
