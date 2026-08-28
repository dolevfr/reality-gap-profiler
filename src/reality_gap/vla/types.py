from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


STATE_DIM = 4
ACTION_DIM = 4
CAMERA_KEYS = ("scene", "wrist")


@dataclass(frozen=True)
class VLAObservation:
    """The complete information available to a learned policy at one timestep."""

    images: dict[str, np.ndarray]
    state: np.ndarray
    task: str
    timestamp_s: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        missing = set(CAMERA_KEYS) - set(self.images)
        if missing:
            raise ValueError(f"Missing policy camera(s): {sorted(missing)}")
        if np.asarray(self.state).shape != (STATE_DIM,):
            raise ValueError(f"Expected {STATE_DIM}D state, got {np.asarray(self.state).shape}")
        if not self.task.strip():
            raise ValueError("VLA task instruction must be non-empty")
        for name, image in self.images.items():
            array = np.asarray(image)
            if array.ndim != 3 or array.shape[2] != 3:
                raise ValueError(f"Camera '{name}' must be HxWx3, got {array.shape}")
            if array.dtype != np.uint8:
                raise ValueError(f"Camera '{name}' must contain uint8 RGB pixels")

    def as_lerobot_observation(self) -> dict[str, np.ndarray]:
        self.validate()
        result = {
            f"observation.images.{name}": np.asarray(image, dtype=np.uint8)
            for name, image in self.images.items()
        }
        result["observation.state"] = np.asarray(self.state, dtype=np.float32)
        return result


def validate_action(action: np.ndarray) -> np.ndarray:
    array = np.asarray(action, dtype=np.float32)
    if array.shape != (ACTION_DIM,):
        raise ValueError(f"Expected {ACTION_DIM}D action [x, y, z, grip], got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("VLA action contains non-finite values")
    return array
