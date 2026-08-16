from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class GapParameters:
    """Physical, perception, and runtime gaps varied by the profiler."""

    object_mass: float = 0.085
    object_friction: float = 0.8
    gripper_friction: float = 1.4
    object_size_scale: float = 1.0
    camera_yaw_deg: float = 0.0
    camera_offset_x: float = 0.0
    camera_offset_y: float = 0.0
    latency_ms: float = 0.0
    actuator_strength: float = 1.0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "GapParameters":
        allowed = {item.name for item in fields(cls)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown gap parameter(s): {', '.join(sorted(unknown))}")
        return cls(**{key: float(value) for key, value in values.items()})


@dataclass(frozen=True)
class SimulationConfig:
    seed: int = 7
    control_dt: float = 0.02
    episode_seconds: float = 5.6
    render_fps: int = 30
    width: int = 640
    height: int = 480


@dataclass(frozen=True)
class SweepConfig:
    episodes: int = 120
    bootstrap_samples: int = 80
    render_failures: int = 3
    render_successes: int = 1


@dataclass(frozen=True)
class ExperimentConfig:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    nominal: GapParameters = field(default_factory=GapParameters)
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    sweep: SweepConfig = field(default_factory=SweepConfig)

    def validate(self) -> None:
        if self.simulation.control_dt <= 0 or self.simulation.episode_seconds <= 0:
            raise ValueError("Simulation timing values must be positive")
        if self.simulation.render_fps <= 0:
            raise ValueError("render_fps must be positive")
        parameter_names = {item.name for item in fields(GapParameters)}
        unknown = set(self.ranges) - parameter_names
        if unknown:
            raise ValueError(f"Ranges contain unknown parameter(s): {sorted(unknown)}")
        for name, bounds in self.ranges.items():
            if len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError(f"Invalid range for {name}: {bounds}")
        if self.sweep.episodes < 1:
            raise ValueError("sweep.episodes must be at least one")


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"Config section '{name}' must be a mapping")
    return value


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    simulation = SimulationConfig(**_section(data, "simulation"))
    nominal = GapParameters.from_mapping(_section(data, "nominal"))
    sweep = SweepConfig(**_section(data, "sweep"))
    ranges = {
        str(key): (float(value[0]), float(value[1]))
        for key, value in _section(data, "ranges").items()
    }
    config = ExperimentConfig(simulation, nominal, ranges, sweep)
    config.validate()
    return config
