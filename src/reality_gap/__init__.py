"""Reality Gap Profiler package."""

import os

# Select the headless-capable backend before any scenario imports MuJoCo.
os.environ.setdefault("MUJOCO_GL", "egl")

from .config import ExperimentConfig, GapParameters, load_config
from .scenarios import LanguagePickPlaceScenario, LanguagePickTask, PegInHoleScenario, PegParameters, PickPlaceScenario, get_scenario
from .simulation import RolloutResult, run_episode, run_peg_episode, run_scenario_episode

__all__ = [
    "ExperimentConfig",
    "GapParameters",
    "RolloutResult",
    "LanguagePickPlaceScenario",
    "LanguagePickTask",
    "PegInHoleScenario",
    "PegParameters",
    "PickPlaceScenario",
    "get_scenario",
    "load_config",
    "run_episode",
    "run_peg_episode",
    "run_scenario_episode",
]

__version__ = "0.2.0"
