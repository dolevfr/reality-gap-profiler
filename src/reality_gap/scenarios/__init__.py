"""Built-in manipulation scenarios."""

from .base import Scenario, ScenarioEvaluation, ScenarioRuntime
from .peg_in_hole import PegInHoleScenario, PegParameters
from .pick_place import PickPlaceScenario


def get_scenario(name: str) -> Scenario:
    """Return a new scenario instance from a stable CLI-facing name."""

    normalized = name.strip().lower().replace("_", "-")
    if normalized in {"pick-place", "pick-and-place"}:
        return PickPlaceScenario()
    if normalized in {"peg-in-hole", "insertion"}:
        return PegInHoleScenario()
    raise ValueError(f"Unknown scenario: {name}")


__all__ = [
    "PegInHoleScenario",
    "PegParameters",
    "PickPlaceScenario",
    "Scenario",
    "ScenarioEvaluation",
    "ScenarioRuntime",
    "get_scenario",
]

