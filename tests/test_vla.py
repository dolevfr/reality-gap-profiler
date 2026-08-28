from pathlib import Path
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest

from reality_gap.config import GapParameters, SimulationConfig
from reality_gap.scenarios import get_scenario
from reality_gap.scenarios.language_pick_place import LanguagePickPlaceScenario, LanguagePickTask, build_language_mjcf
from reality_gap.scenarios.peg_in_hole import PegInHoleScenario, PegParameters
from reality_gap.vla.dataset import collect_expert_episode, generate_lerobot_dataset, lerobot_features
from reality_gap.vla.diagnostic_policy import PixelLanguageActionPolicy, load_visual_calibrators
from reality_gap.vla.evaluation import RobustnessCondition, evaluate_policy_suite
from reality_gap.vla.perturbations import VisualPerturbation
from reality_gap.vla.policies import MockVLAPolicy
from reality_gap.vla.rollout import run_vla_episode
from reality_gap.vla.types import VLAObservation


VLA_SIM = SimulationConfig(control_dt=0.02, episode_seconds=5.6, render_fps=5, width=64, height=64)


def test_language_scenario_compiles_and_has_two_policy_cameras():
    import mujoco

    model = mujoco.MjModel.from_xml_string(build_language_mjcf(GapParameters()))
    assert model.camera("scene").id >= 0
    assert model.camera("wrist").id >= 0
    assert model.geom("object_geom").id >= 0
    assert model.geom("blue_object_geom").id >= 0
    assert model.geom("blue_target_pad").id >= 0
    assert isinstance(get_scenario("vla-pick-place"), LanguagePickPlaceScenario)


def test_both_scenarios_share_four_dimensional_action_contract():
    action = np.array([0.1, -0.1, -0.2, 0.01], dtype=np.float32)
    np.testing.assert_allclose(
        LanguagePickPlaceScenario().controls_from_action(action),
        [0.1, -0.1, -0.2, 0.01, 0.01],
    )
    np.testing.assert_allclose(PegInHoleScenario().controls_from_action(action), action[:3])


def test_language_changes_goal_without_changing_initial_pixels():
    orange = collect_expert_episode(
        LanguagePickPlaceScenario(LanguagePickTask("orange", "green")),
        GapParameters(),
        VLA_SIM,
        seed=91,
        dataset_fps=5,
        camera_width=64,
        camera_height=64,
    )
    blue = collect_expert_episode(
        LanguagePickPlaceScenario(LanguagePickTask("blue", "blue")),
        GapParameters(),
        VLA_SIM,
        seed=91,
        dataset_fps=5,
        camera_width=64,
        camera_height=64,
    )
    assert orange.instruction != blue.instruction
    np.testing.assert_array_equal(
        orange.frames[0].observation.images["scene"],
        blue.frames[0].observation.images["scene"],
    )
    np.testing.assert_allclose(orange.frames[0].observation.state, [0, 0, -0.12, 0])


def test_policy_observation_contains_pixels_state_and_language_but_no_oracle_pose():
    episode = collect_expert_episode(
        LanguagePickPlaceScenario(LanguagePickTask("orange", "blue")),
        GapParameters(),
        VLA_SIM,
        seed=92,
        dataset_fps=5,
        camera_width=64,
        camera_height=64,
    )
    observation = episode.frames[0].observation
    frame = observation.as_lerobot_observation()
    assert set(frame) == {
        "observation.images.scene",
        "observation.images.wrist",
        "observation.state",
    }
    assert all("object" not in key and "target" not in key for key in frame)
    assert observation.task == "Pick up the orange cube and place it in the blue bin."


def test_camera_extrinsic_gap_changes_policy_pixels_not_oracle_labels():
    task = LanguagePickTask("orange", "green")
    nominal = collect_expert_episode(
        LanguagePickPlaceScenario(task),
        GapParameters(),
        VLA_SIM,
        seed=93,
        dataset_fps=5,
        camera_width=64,
        camera_height=64,
    )
    shifted = collect_expert_episode(
        LanguagePickPlaceScenario(task),
        GapParameters(camera_offset_x=0.02, camera_yaw_deg=8.0),
        VLA_SIM,
        seed=93,
        dataset_fps=5,
        camera_width=64,
        camera_height=64,
    )
    assert nominal.result.success and shifted.result.success
    assert not np.array_equal(
        nominal.frames[0].observation.images["scene"],
        shifted.frames[0].observation.images["scene"],
    )
    # The wrist camera is attached to the robot, so moving the external camera
    # must not silently alter that independent observation stream.
    np.testing.assert_array_equal(
        nominal.frames[0].observation.images["wrist"],
        shifted.frames[0].observation.images["wrist"],
    )


def test_visual_perturbations_are_deterministic_and_do_not_mutate_source():
    source = {"scene": np.full((32, 32, 3), 128, dtype=np.uint8), "wrist": np.full((32, 32, 3), 64, dtype=np.uint8)}
    perturbation = VisualPerturbation(brightness=0.7, noise_std=4, blur_radius=1, occlusion_fraction=0.1, seed=4)
    first = perturbation(source, 2)
    second = perturbation(source, 2)
    np.testing.assert_array_equal(first["scene"], second["scene"])
    assert not np.array_equal(first["scene"], source["scene"])
    assert np.all(source["scene"] == 128)


def test_mock_vla_executes_a_recorded_expert_closed_loop():
    task = LanguagePickTask("blue", "green")
    demonstration = collect_expert_episode(
        LanguagePickPlaceScenario(task),
        GapParameters(),
        VLA_SIM,
        seed=81,
        dataset_fps=10,
        camera_width=64,
        camera_height=64,
    )
    policy = MockVLAPolicy([frame.action for frame in demonstration.frames])
    result = run_vla_episode(
        LanguagePickPlaceScenario(task),
        GapParameters(),
        policy,
        VLA_SIM,
        seed=81,
        policy_fps=10,
        camera_width=64,
        camera_height=64,
    )
    assert result.success
    assert result.policy_name == "mock-vla"
    assert result.inference_count == len(demonstration.frames)
    assert result.mean_inference_latency_ms >= 0


def test_profiler_targeted_pixel_language_policy_recovers_held_out_camera_shift():
    calibrators = load_visual_calibrators(
        Path(__file__).parents[1] / "docs" / "media" / "pixel_language_calibrators.json"
    )
    task = LanguagePickTask("orange", "green")
    results = {}
    for key in ("without_profiler", "with_profiler"):
        policy = PixelLanguageActionPolicy(calibrators[key], name=key, policy_fps=10)
        results[key] = run_vla_episode(
            LanguagePickPlaceScenario(task),
            GapParameters(camera_offset_x=0.025),
            policy,
            VLA_SIM,
            seed=903,
            policy_fps=10,
            camera_width=96,
            camera_height=96,
        )
    assert not results["without_profiler"].success
    assert results["with_profiler"].success
    assert results["with_profiler"].placement_error_m < 0.01


def test_lerobot_feature_schema_is_qualia_compatible():
    features = lerobot_features(256, 256, use_videos=True)
    assert features["observation.images.scene"]["dtype"] == "video"
    assert features["observation.images.wrist"]["shape"] == (256, 256, 3)
    assert features["observation.state"]["shape"] == (4,)
    assert features["action"]["names"] == ["x", "y", "z", "grip"]


def test_robustness_evaluation_writes_machine_and_human_readable_reports(tmp_path):
    policy = MockVLAPolicy(np.array([0.0, 0.0, -0.12, 0.0], dtype=np.float32))
    short = SimulationConfig(control_dt=0.02, episode_seconds=0.12, render_fps=5, width=64, height=64)
    frame, report = evaluate_policy_suite(
        {"mock": policy},
        tmp_path,
        conditions=(RobustnessCondition("nominal", {}),),
        episodes_per_condition=1,
        simulation=short,
        policy_fps=5,
        camera_size=64,
        render_first_failure=False,
    )
    assert len(frame) == 1
    assert report.exists()
    assert (tmp_path / "vla_rollouts.csv").exists()
    assert (tmp_path / "robustness_summary.csv").exists()
    assert (tmp_path / "robustness.png").exists()


def test_generated_dataset_reopens_with_lerobot_v3(tmp_path, monkeypatch):
    if importlib.util.find_spec("lerobot") is None:
        pytest.skip("LeRobot optional dependency is not installed")
    root = tmp_path / "dataset"
    script = r'''
from pathlib import Path
import sys
from reality_gap.config import SimulationConfig
from reality_gap.vla.dataset import generate_lerobot_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset
root = Path(sys.argv[1])
sim = SimulationConfig(control_dt=.02, episode_seconds=5.6, render_fps=5, width=64, height=64)
generate_lerobot_dataset(root, episodes=1, simulation=sim, dataset_fps=5, camera_width=64, camera_height=64, use_videos=False)
dataset = LeRobotDataset("local/reality-gap-vla", root=root)
item = dataset[0]
assert dataset.num_episodes == 1
assert tuple(item["observation.images.scene"].shape) == (3, 64, 64)
assert tuple(item["observation.images.wrist"].shape) == (3, 64, 64)
assert tuple(item["observation.state"].shape) == (4,)
assert tuple(item["action"].shape) == (4,)
assert item["task"].startswith("Pick up the")
'''
    environment = dict(os.environ, HF_HOME=str(tmp_path / "hf-cache"), MUJOCO_GL="egl")
    completed = subprocess.run(
        [sys.executable, "-c", script, str(root)],
        text=True,
        capture_output=True,
        env=environment,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert (root / "generation_manifest.json").exists()
