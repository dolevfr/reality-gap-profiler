from dataclasses import replace
import os
import subprocess
import sys

import pytest

import reality_gap  # Select EGL before importing MuJoCo directly.
import mujoco
from reality_gap.config import GapParameters, SimulationConfig
from reality_gap.scenarios import PegInHoleScenario, PegParameters, PickPlaceScenario, get_scenario
from reality_gap.scenarios.peg_in_hole import build_peg_mjcf, load_peg_config
from reality_gap.simulation import run_peg_episode, run_scenario_episode


PEG_SIM = SimulationConfig(seed=11, control_dt=0.02, episode_seconds=4.2, render_fps=12, width=320, height=240)


def test_scenario_registry_uses_stable_names():
    assert isinstance(get_scenario("pick-place"), PickPlaceScenario)
    assert isinstance(get_scenario("peg_in_hole"), PegInHoleScenario)
    with pytest.raises(ValueError, match="Unknown scenario"):
        get_scenario("dishwashing")


def test_generic_engine_preserves_pick_place_api():
    result = run_scenario_episode(PickPlaceScenario(), GapParameters(), SimulationConfig(), seed=2)
    assert result.scenario == "pick-place"
    assert result.success
    assert result.as_record()["placement_error_m"] < 0.055


def test_peg_config_and_model_compile():
    simulation, parameters = load_peg_config("configs/peg_in_hole.yaml")
    model = mujoco.MjModel.from_xml_string(build_peg_mjcf(parameters))
    assert simulation.episode_seconds == 4.2
    assert model.nu == 3
    assert model.geom("peg_geom").id >= 0
    assert model.site("hole_center").id >= 0


def test_nominal_peg_insertion_succeeds_deterministically():
    first = run_peg_episode(PegParameters(), PEG_SIM, seed=5)
    second = run_peg_episode(PegParameters(), PEG_SIM, seed=5)
    assert first.success and second.success
    assert first.failure_mode == "success"
    assert first.insertion_depth_m == second.insertion_depth_m
    assert first.insertion_depth_m > 0.05
    assert first.max_contact_force_n < 1.0


def test_miscalibrated_peg_jams_at_fixture():
    result = run_peg_episode(PegParameters(perception_offset_x=0.006), PEG_SIM, seed=5)
    assert not result.success
    assert result.failure_mode == "jammed"
    assert result.first_contact_s is not None
    assert result.insertion_depth_m < 0.01
    assert result.max_contact_force_n > 1.0


def test_tilted_peg_jams_despite_centered_target():
    result = run_peg_episode(PegParameters(peg_tilt_deg=3.0), PEG_SIM, seed=5)
    assert not result.success
    assert result.failure_mode == "jammed"


def test_peg_headless_renderer_writes_video(tmp_path):
    output = tmp_path / "peg.mp4"
    environment = dict(os.environ, MUJOCO_GL="egl")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "reality_gap.cli",
            "demo",
            "--scenario",
            "peg-in-hole",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert completed.returncode == 0, completed.stderr
    assert "success=True" in completed.stdout
    assert output.exists()
    assert output.stat().st_size > 1_000
