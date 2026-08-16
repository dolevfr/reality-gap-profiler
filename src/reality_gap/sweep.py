from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import ExperimentConfig, GapParameters
from .simulation import RolloutResult, run_episode


def latin_hypercube(ranges: dict[str, tuple[float, float]], n: int, seed: int) -> list[GapParameters]:
    """Generate a space-filling randomized design without a SciPy dependency."""

    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    names = list(ranges)
    samples = np.empty((n, len(names)), dtype=float)
    for column, name in enumerate(names):
        low, high = ranges[name]
        strata = (np.arange(n) + rng.random(n)) / n
        rng.shuffle(strata)
        samples[:, column] = low + strata * (high - low)
    return [GapParameters.from_mapping(dict(zip(names, row))) for row in samples]


def sample_parameters(config: ExperimentConfig, n: int | None = None) -> list[GapParameters]:
    n = config.sweep.episodes if n is None else n
    partials = latin_hypercube(config.ranges, n, config.simulation.seed)
    return [replace(config.nominal, **{name: item.as_dict()[name] for name in config.ranges}) for item in partials]


def results_frame(results: Iterable[RolloutResult]) -> pd.DataFrame:
    return pd.DataFrame([result.as_record() for result in results])


def run_sweep(
    config: ExperimentConfig,
    output_dir: str | Path,
    *,
    episodes: int | None = None,
    render_selected: bool = True,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = sample_parameters(config, episodes)
    results: list[RolloutResult] = []
    rendered_failures = 0
    rendered_successes = 0
    for episode_id, params in enumerate(parameters):
        seed = config.simulation.seed + episode_id
        result = run_episode(params, config.simulation, seed=seed, episode_id=episode_id)
        should_render = False
        if render_selected and result.success and rendered_successes < config.sweep.render_successes:
            rendered_successes += 1
            should_render = True
        elif render_selected and not result.success and rendered_failures < config.sweep.render_failures:
            rendered_failures += 1
            should_render = True
        if should_render:
            result = run_episode(
                params,
                config.simulation,
                seed=seed,
                episode_id=episode_id,
                video_path=output_dir / "videos" / f"episode_{episode_id:04d}_{result.failure_mode}.mp4",
            )
        results.append(result)
        results_frame(results).to_csv(output_dir / "rollouts.csv", index=False)
    return results_frame(results)
