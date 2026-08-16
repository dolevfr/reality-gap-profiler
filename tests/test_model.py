import mujoco

from reality_gap.config import GapParameters
from reality_gap.model import build_mjcf


def test_model_compiles_and_contains_named_elements():
    model = mujoco.MjModel.from_xml_string(build_mjcf(GapParameters()))
    assert model.nu == 5
    assert model.joint("object_free").qposadr >= 0
    assert model.camera("overview").id >= 0


def test_parameters_change_compiled_physics():
    light = mujoco.MjModel.from_xml_string(build_mjcf(GapParameters(object_mass=0.04)))
    heavy = mujoco.MjModel.from_xml_string(build_mjcf(GapParameters(object_mass=0.22)))
    body_id = light.body("object").id
    assert light.body_mass[body_id] < heavy.body_mass[body_id]

