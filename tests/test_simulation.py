from dataclasses import replace

from reality_gap.config import SimulationConfig, GapParameters
from reality_gap.simulation import run_episode


FAST = SimulationConfig(control_dt=0.02, episode_seconds=5.6, render_fps=15, width=320, height=240)


def test_episode_is_deterministic():
    first = run_episode(GapParameters(), FAST, seed=11)
    second = run_episode(GapParameters(), FAST, seed=11)
    assert first.success == second.success
    assert first.failure_mode == second.failure_mode
    assert first.final_object_x == second.final_object_x


def test_large_camera_offset_causes_perception_failure():
    result = run_episode(GapParameters(camera_offset_x=0.09), FAST, seed=3)
    assert not result.success
    assert result.failure_mode == "perception_miss"


def test_nominal_episode_reaches_target():
    result = run_episode(GapParameters(), FAST, seed=3)
    assert result.success, result
    assert result.placement_error_m < 0.055


def test_headless_renderer_writes_playable_video(tmp_path):
    output = tmp_path / "smoke.mp4"
    short = replace(FAST, episode_seconds=0.3, render_fps=10)
    result = run_episode(GapParameters(), short, seed=3, video_path=output)
    assert result.video_path == str(output)
    assert output.exists()
    assert output.stat().st_size > 1_000
