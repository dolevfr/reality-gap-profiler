"""Built-in manipulation scenarios."""

from .base import Scenario, ScenarioEvaluation, ScenarioRuntime
from .language_pick_place import LanguagePickPlaceScenario, LanguagePickTask
from .peg_in_hole import PegInHoleScenario, PegParameters
from .pick_place import PickPlaceScenario


def get_scenario(name: str) -> Scenario:
    """Return a new scenario instance from a stable CLI-facing name."""

    normalized = name.strip().lower().replace("_", "-")
    if normalized in {"pick-place", "pick-and-place"}:
        return PickPlaceScenario()
    if normalized in {"peg-in-hole", "insertion"}:
        return PegInHoleScenario()
    if normalized in {"language-pick-place", "vla-pick-place"}:
        return LanguagePickPlaceScenario()
    raise ValueError(f"Unknown scenario: {name}")


__all__ = [
    "PegInHoleScenario",
    "PegParameters",
    "PickPlaceScenario",
    "LanguagePickPlaceScenario",
    "LanguagePickTask",
    "Scenario",
    "ScenarioEvaluation",
    "ScenarioRuntime",
    "get_scenario",
]
