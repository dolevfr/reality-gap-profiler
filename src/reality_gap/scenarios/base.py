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
    metrics: dict[str, float | bool | None]


class Scenario(ABC):
    """Contract implemented by every Reality Gap Profiler task."""

    name: str
    default_camera: str = "overview"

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

