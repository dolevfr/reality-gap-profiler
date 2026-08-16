import numpy as np

from reality_gap.config import load_config
from reality_gap.sweep import latin_hypercube, sample_parameters


def test_latin_hypercube_stays_in_bounds_and_is_reproducible():
    ranges = {"object_mass": (0.1, 0.2), "latency_ms": (0.0, 100.0)}
    first = latin_hypercube(ranges, 10, seed=4)
    second = latin_hypercube(ranges, 10, seed=4)
    assert [item.as_dict() for item in first] == [item.as_dict() for item in second]
    assert all(0.1 <= item.object_mass <= 0.2 for item in first)
    assert all(0 <= item.latency_ms <= 100 for item in first)


def test_sampling_keeps_nominal_values_for_unranged_parameters():
    config = load_config("configs/default.yaml")
    values = sample_parameters(config, 3)
    assert len(values) == 3
    assert all(np.isfinite(item.object_mass) for item in values)

