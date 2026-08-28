from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .config import GapParameters


TARGET_XY = np.array([0.22, 0.12], dtype=float)
OBJECT_NOMINAL_XY = np.array([-0.14, -0.04], dtype=float)


@dataclass(frozen=True)
class Command:
    x: float
    y: float
    z: float
    grip: float
    stage: str

    def controls(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z, self.grip, self.grip], dtype=float)

    def action(self) -> np.ndarray:
        """Return the embodiment-independent VLA action representation."""

        return np.array([self.x, self.y, self.z, self.grip], dtype=np.float32)


def perceived_object_xy(actual_xy: np.ndarray, params: GapParameters) -> np.ndarray:
    """Apply a camera-extrinsic error to an otherwise perfect object observation."""

    yaw = math.radians(params.camera_yaw_deg)
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    return rotation @ actual_xy + np.array([params.camera_offset_x, params.camera_offset_y])


class ScriptedPickPlacePolicy:
    """Time-based production-style policy whose commands can be delayed."""

    # Joint z is tool-body displacement; TCP height is 0.315 + z.
    def __init__(
        self,
        params: GapParameters,
        object_xy: np.ndarray,
        control_dt: float,
        *,
        target_xy: np.ndarray | None = None,
        grip_command: float = 0.0125,
    ):
        self.pick_xy = perceived_object_xy(object_xy, params)
        self.target_xy = TARGET_XY.copy() if target_xy is None else np.asarray(target_xy, dtype=float)
        self.grip_command = float(grip_command)
        delay_steps = max(0, int(round(params.latency_ms / (1000.0 * control_dt))))
        initial = Command(float(self.pick_xy[0]), float(self.pick_xy[1]), -0.12, 0.0, "warmup")
        self._queue: deque[Command] = deque([initial] * delay_steps)

    def desired(self, time_s: float) -> Command:
        def blend(start: float, end: float) -> float:
            value = float(np.clip((time_s - start) / (end - start), 0.0, 1.0))
            return value * value * (3.0 - 2.0 * value)

        if time_s <= 0.50:
            stage, xy, z, grip = "approach", self.pick_xy, -0.135, 0.0
        elif time_s <= 1.20:
            stage, xy = "descend", self.pick_xy
            z, grip = -0.135 + (-0.285 + 0.135) * blend(0.50, 1.20), 0.0
        elif time_s <= 1.65:
            stage, xy, z = "close", self.pick_xy, -0.285
            grip = self.grip_command * blend(1.20, 1.65)
        elif time_s <= 2.25:
            stage, xy, grip = "lift", self.pick_xy, self.grip_command
            z = -0.285 + 0.150 * blend(1.65, 2.25)
        elif time_s <= 3.35:
            stage, z, grip = "transfer", -0.135, self.grip_command
            alpha = blend(2.25, 3.35)
            xy = self.pick_xy + (self.target_xy - self.pick_xy) * alpha
        elif time_s <= 4.00:
            stage, xy, grip = "lower", self.target_xy, self.grip_command
            z = -0.135 + (-0.265 + 0.135) * blend(3.35, 4.00)
        elif time_s <= 4.45:
            stage, xy, z = "release", self.target_xy, -0.265
            grip = self.grip_command * (1.0 - blend(4.00, 4.45))
        elif time_s <= 5.60:
            stage, xy, grip = "retreat", self.target_xy, 0.0
            z = -0.265 + 0.145 * blend(4.45, 5.20)
        else:
            stage, xy, z, grip = "done", self.target_xy, -0.12, 0.0
        return Command(float(xy[0]), float(xy[1]), float(z), float(grip), stage)

    def command(self, time_s: float) -> Command:
        desired = self.desired(time_s)
        self._queue.append(desired)
        return self._queue.popleft()
