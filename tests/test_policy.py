import numpy as np

from reality_gap.config import GapParameters
from reality_gap.policy import ScriptedPickPlacePolicy, perceived_object_xy


def test_zero_extrinsic_error_preserves_location():
    point = np.array([-0.1, 0.04])
    np.testing.assert_allclose(perceived_object_xy(point, GapParameters()), point)


def test_camera_offset_changes_pick_location():
    point = np.array([-0.1, 0.04])
    observed = perceived_object_xy(point, GapParameters(camera_offset_x=0.03))
    np.testing.assert_allclose(observed, [-0.07, 0.04])


def test_latency_delays_stage_commands():
    policy = ScriptedPickPlacePolicy(GapParameters(latency_ms=100), np.array([-0.14, -0.04]), 0.02)
    commands = [policy.command(index * 0.02) for index in range(8)]
    assert all(command.stage == "warmup" for command in commands[:5])
    assert commands[5].stage == "approach"

