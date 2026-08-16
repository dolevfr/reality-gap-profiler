"""Reality Gap Profiler package."""

from .config import ExperimentConfig, GapParameters, load_config
from .simulation import RolloutResult, run_episode

__all__ = [
    "ExperimentConfig",
    "GapParameters",
    "RolloutResult",
    "load_config",
    "run_episode",
]

__version__ = "0.1.0"

