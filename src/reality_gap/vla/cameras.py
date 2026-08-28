from __future__ import annotations

import mujoco
import numpy as np


class MuJoCoCameraRig:
    """Captures the exact RGB views exposed to the VLA policy."""

    def __init__(self, model: mujoco.MjModel, width: int = 256, height: int = 256):
        if width < 32 or height < 32:
            raise ValueError("Policy camera resolution must be at least 32x32")
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.width = width
        self.height = height

    def capture(
        self,
        data: mujoco.MjData,
        camera_names: tuple[str, ...] = ("scene", "wrist"),
    ) -> dict[str, np.ndarray]:
        images: dict[str, np.ndarray] = {}
        for name in camera_names:
            self.renderer.update_scene(data, camera=name)
            images[name] = np.asarray(self.renderer.render(), dtype=np.uint8).copy()
        return images

    def close(self) -> None:
        self.renderer.close()

    def __enter__(self) -> "MuJoCoCameraRig":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
