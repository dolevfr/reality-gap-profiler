from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from scipy import ndimage

from ..config import GapParameters
from ..policy import ScriptedPickPlacePolicy
from ..scenarios.language_pick_place import BLUE_TARGET, GREEN_TARGET
from .types import VLAObservation, validate_action


def _components(mask: np.ndarray) -> list[tuple[int, float, float]]:
    labels, count = ndimage.label(mask)
    components: list[tuple[int, float, float]] = []
    for label in range(1, count + 1):
        ys, xs = np.nonzero(labels == label)
        if len(xs) > 2:
            components.append((len(xs), float(xs.mean()), float(ys.mean())))
    return components


def visual_features(image: np.ndarray, object_color: str, *, anchor_relative: bool) -> np.ndarray:
    """Extract compact RGB features without simulator labels or object poses.

    This intentionally small feature extractor makes the README ablation quick
    to reproduce on a laptop. It is a diagnostic VLA baseline, not a replacement
    for the end-to-end SmolVLA checkpoint interface elsewhere in this package.
    """

    image = np.asarray(image, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an HxWx3 RGB image")
    height, width = image.shape[:2]
    red, green_channel, blue_channel = (image[:, :, index].astype(float) for index in range(3))
    orange_components = _components(
        (red > 150) & (red > green_channel * 1.5) & (green_channel > 35) & (blue_channel < 110)
    )
    blue_components = _components(
        (blue_channel > 105) & (blue_channel > red * 1.5) & (red < 120) & (green_channel < 180)
    )
    green_components = _components(
        (green_channel > 90) & (green_channel > red * 1.4) & (red < 130) & (blue_channel < 170)
    )
    try:
        orange_cube = max(orange_components, key=lambda item: item[0])
        blue_bin = max(
            (item for item in blue_components if item[1] > 0.60 * width and item[2] > 0.30 * height),
            key=lambda item: item[0],
        )
        blue_cube = max(
            (item for item in blue_components if item[1] < 0.60 * width and item[2] > 0.30 * height),
            key=lambda item: item[0],
        )
        green_bin = max(
            (item for item in green_components if item[1] > 0.55 * width and item[2] > 0.25 * height),
            key=lambda item: item[0],
        )
    except ValueError as exc:
        raise ValueError("Could not locate all colored workcell landmarks in the scene RGB frame") from exc

    selected = orange_cube if object_color == "orange" else blue_cube
    if not anchor_relative:
        return np.asarray([selected[1] / width, selected[2] / height], dtype=np.float64)
    return np.asarray(
        [
            (selected[1] - green_bin[1]) / width,
            (selected[2] - green_bin[2]) / height,
            (selected[1] - blue_bin[1]) / width,
            (selected[2] - blue_bin[2]) / height,
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class LinearVisualCalibrator:
    """A learned RGB-to-workspace projection used for the local VLA ablation."""

    coefficients: np.ndarray
    intercept: np.ndarray
    anchor_relative: bool

    def __post_init__(self) -> None:
        coefficients = np.asarray(self.coefficients, dtype=np.float64)
        intercept = np.asarray(self.intercept, dtype=np.float64)
        expected_features = 4 if self.anchor_relative else 2
        if coefficients.shape != (2, expected_features) or intercept.shape != (2,):
            raise ValueError("Invalid visual calibrator dimensions")
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "intercept", intercept)

    def predict(self, image: np.ndarray, object_color: str) -> np.ndarray:
        features = visual_features(image, object_color, anchor_relative=self.anchor_relative)
        return self.coefficients @ features + self.intercept

    def as_dict(self) -> dict[str, object]:
        return {
            "coefficients": self.coefficients.tolist(),
            "intercept": self.intercept.tolist(),
            "anchor_relative": self.anchor_relative,
        }

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "LinearVisualCalibrator":
        return cls(
            coefficients=np.asarray(value["coefficients"], dtype=float),
            intercept=np.asarray(value["intercept"], dtype=float),
            anchor_relative=bool(value["anchor_relative"]),
        )


def load_visual_calibrators(path: str | Path) -> dict[str, LinearVisualCalibrator]:
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: LinearVisualCalibrator.from_dict(value) for name, value in values.items()}


class PixelLanguageActionPolicy:
    """Small learned perception + language + action baseline for local ablations.

    At inference it sees only scene RGB, robot state and an instruction. A learned
    visual projection estimates the selected cube location; language selects the
    cube and destination; an action primitive emits canonical VLA actions.
    """

    def __init__(
        self,
        calibrator: LinearVisualCalibrator,
        *,
        name: str,
        policy_fps: int = 10,
    ):
        if policy_fps <= 0:
            raise ValueError("policy_fps must be positive")
        self.calibrator = calibrator
        self.name = name
        self.policy_fps = policy_fps
        self.task = ""
        self._step = 0
        self._trajectory: ScriptedPickPlacePolicy | None = None
        self.last_pick_xy: np.ndarray | None = None

    def reset(self, task: str) -> None:
        if not task:
            raise ValueError("Task must be non-empty")
        self.task = task
        self._step = 0
        self._trajectory = None
        self.last_pick_xy = None

    def _parse_task(self) -> tuple[str, str]:
        match = re.search(r"(?:the )?(orange|blue) cube.*(?:the )?(green|blue) bin", self.task.lower())
        if match is None:
            raise ValueError(f"Unsupported manipulation instruction: {self.task}")
        return match.group(1), match.group(2)

    def select_action(self, observation: VLAObservation) -> np.ndarray:
        observation.validate()
        if not self.task:
            raise RuntimeError("Policy must be reset before inference")
        if self._trajectory is None:
            object_color, target_color = self._parse_task()
            self.last_pick_xy = self.calibrator.predict(observation.images["scene"], object_color)
            target_xy = GREEN_TARGET if target_color == "green" else BLUE_TARGET
            self._trajectory = ScriptedPickPlacePolicy(
                GapParameters(),
                self.last_pick_xy,
                control_dt=0.02,
                target_xy=target_xy,
                grip_command=0.017,
            )
        command = self._trajectory.command(self._step / self.policy_fps)
        self._step += 1
        return validate_action(command.action())
