from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class VisualPerturbation:
    """Deterministic sensor corruptions for held-out VLA evaluation."""

    brightness: float = 1.0
    noise_std: float = 0.0
    blur_radius: float = 0.0
    occlusion_fraction: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.brightness <= 0:
            raise ValueError("brightness must be positive")
        if self.noise_std < 0 or self.blur_radius < 0:
            raise ValueError("noise and blur must be non-negative")
        if not 0 <= self.occlusion_fraction < 1:
            raise ValueError("occlusion_fraction must be in [0, 1)")

    def __call__(self, images: dict[str, np.ndarray], step: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed + step)
        result: dict[str, np.ndarray] = {}
        for camera_index, (name, source) in enumerate(images.items()):
            array = np.asarray(source, dtype=np.float32) * self.brightness
            if self.noise_std:
                array += rng.normal(0.0, self.noise_std, size=array.shape)
            array = np.clip(array, 0, 255).astype(np.uint8)
            if self.blur_radius:
                array = np.asarray(Image.fromarray(array).filter(ImageFilter.GaussianBlur(self.blur_radius)))
            if self.occlusion_fraction:
                height, width = array.shape[:2]
                side = int(round(np.sqrt(self.occlusion_fraction) * min(height, width)))
                max_x = max(1, width - side)
                max_y = max(1, height - side)
                x = int(rng.integers(0, max_x))
                y = int(rng.integers(0, max_y))
                array = array.copy()
                array[y : y + side, x : x + side] = 0
            result[name] = array
        return result
