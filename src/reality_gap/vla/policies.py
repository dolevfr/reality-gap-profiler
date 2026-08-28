from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Protocol

import numpy as np

from .types import VLAObservation, validate_action


class VLAPolicy(Protocol):
    name: str

    def reset(self, task: str) -> None:
        ...

    def select_action(self, observation: VLAObservation) -> np.ndarray:
        ...


class MockVLAPolicy:
    """Deterministic policy used to validate the complete closed-loop plumbing."""

    name = "mock-vla"

    def __init__(self, actions: list[np.ndarray] | np.ndarray):
        array = np.asarray(actions, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        self.actions = [validate_action(item) for item in array]
        self._queue: deque[np.ndarray] = deque()

    def reset(self, task: str) -> None:
        if not task:
            raise ValueError("Task must be non-empty")
        self._queue = deque(item.copy() for item in self.actions)

    def select_action(self, observation: VLAObservation) -> np.ndarray:
        observation.validate()
        if len(self._queue) > 1:
            return self._queue.popleft()
        if not self._queue:
            raise RuntimeError("MockVLAPolicy must be reset before inference")
        return self._queue[0].copy()


class LeRobotVLAPolicy:
    """Adapter for SmolVLA/π0 checkpoints trained with LeRobot or Qualia.

    Heavy ML imports are intentionally lazy: ordinary simulation and tests do not
    require a model download or a CUDA device.
    """

    name = "lerobot-vla"

    def __init__(
        self,
        policy_path: str,
        *,
        dataset_repo_id: str,
        dataset_root: str | Path | None = None,
        device: str = "cpu",
        local_files_only: bool = False,
    ):
        try:
            import torch
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
            from lerobot.policies.factory import make_policy, make_pre_post_processors
        except ImportError as exc:
            raise RuntimeError(
                "Install the 'vla' extra (LeRobot 0.4.4) before loading a VLA checkpoint"
            ) from exc

        self._torch = torch
        self.device = torch.device(device)
        self.dataset_meta = LeRobotDatasetMetadata(dataset_repo_id, root=dataset_root)
        config = PreTrainedConfig.from_pretrained(
            policy_path,
            local_files_only=local_files_only,
            device=device,
        )
        self.policy = make_policy(config, ds_meta=self.dataset_meta)
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=policy_path,
            dataset_stats=self.dataset_meta.stats,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.task = ""

    def reset(self, task: str) -> None:
        self.task = task
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def select_action(self, observation: VLAObservation) -> np.ndarray:
        from lerobot.utils.control_utils import predict_action

        observation.validate()
        if not self.task:
            raise RuntimeError("Policy must be reset with a task before inference")
        value = predict_action(
            observation=observation.as_lerobot_observation(),
            policy=self.policy,
            device=self.device,
            preprocessor=self.preprocessor,
            postprocessor=self.postprocessor,
            use_amp=bool(self.policy.config.use_amp),
            task=self.task,
            robot_type="mujoco_cartesian",
        )
        return validate_action(value.squeeze(0).detach().cpu().numpy())
