from pathlib import Path

import pytest

from reality_gap.config import GapParameters, load_config


def test_default_config_loads():
    config = load_config(Path("configs/default.yaml"))
    assert config.sweep.episodes == 120
    assert config.nominal.object_mass > 0
    assert "camera_yaw_deg" in config.ranges


def test_unknown_parameter_is_rejected():
    with pytest.raises(ValueError, match="Unknown gap"):
        GapParameters.from_mapping({"made_up": 1.0})


def test_invalid_range_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("ranges:\n  object_mass: [2, 1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid range"):
        load_config(path)

