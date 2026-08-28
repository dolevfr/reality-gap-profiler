from __future__ import annotations

from xml.sax.saxutils import escape

from .config import GapParameters


def build_mjcf(params: GapParameters) -> str:
    """Build the workcell MJCF with episode-specific physical parameters."""

    size = 0.020 * params.object_size_scale
    mass = params.object_mass
    object_friction = params.object_friction
    gripper_friction = params.gripper_friction
    strength = params.actuator_strength
    camera_yaw = params.camera_yaw_deg
    kp_xy = 850.0 * strength
    kp_z = 1050.0 * strength
    kp_grip = 520.0 * strength
    return f"""
<mujoco model="reality_gap_cell">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <global offwidth="1280" offheight="960" azimuth="135" elevation="-24"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.7 0.7 0.7" specular="0.2 0.2 0.2"/>
  </visual>
  <default>
    <joint damping="12" armature="0.03"/>
    <geom condim="4" solref="0.006 1" solimp="0.95 0.99 0.002"/>
  </default>
  <asset>
    <texture name="floor_tex" type="2d" builtin="checker" rgb1="0.11 0.13 0.16" rgb2="0.16 0.18 0.22" width="512" height="512"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="3 3" reflectance="0.12"/>
    <material name="robot_dark" rgba="0.09 0.12 0.16 1" specular="0.65" shininess="0.55"/>
    <material name="robot_blue" rgba="0.10 0.42 0.70 1" specular="0.55" shininess="0.5"/>
    <material name="finger" rgba="0.18 0.20 0.22 1" specular="0.15" shininess="0.2"/>
    <material name="object" rgba="0.96 0.42 0.10 1" specular="0.2" shininess="0.25"/>
    <material name="target" rgba="0.10 0.78 0.48 0.38" emission="0.15"/>
  </asset>
  <worldbody>
    <light pos="0 -0.3 1.3" dir="0 0.2 -1" directional="true" castshadow="true"/>
    <light pos="-0.7 0.5 0.8" dir="0.6 -0.3 -0.7" diffuse="0.35 0.4 0.5"/>
    <geom name="floor" type="plane" size="2 2 0.1" material="floor_mat" friction="1.0 0.01 0.001"/>
    <geom name="table" type="box" pos="0 0 0.015" size="0.42 0.32 0.015" rgba="0.55 0.58 0.62 1" friction="0.9 0.01 0.001"/>
    <geom name="target_pad" type="cylinder" pos="0.22 0.12 0.033" size="0.065 0.003" material="target" contype="0" conaffinity="0"/>
    <geom type="box" pos="0.22 0.18 0.055" size="0.07 0.008 0.025" rgba="0.10 0.65 0.40 0.7"/>
    <geom type="box" pos="0.22 0.06 0.055" size="0.07 0.008 0.025" rgba="0.10 0.65 0.40 0.7"/>
    <geom type="box" pos="0.28 0.12 0.055" size="0.008 0.052 0.025" rgba="0.10 0.65 0.40 0.7"/>
    <geom type="box" pos="0.16 0.12 0.055" size="0.008 0.052 0.025" rgba="0.10 0.65 0.40 0.7"/>

    <body name="gantry" pos="0 0 0.44">
      <geom type="box" pos="0 0 0.05" size="0.39 0.025 0.025" material="robot_dark" contype="0" conaffinity="0"/>
      <geom type="box" pos="-0.37 0 -0.20" size="0.025 0.025 0.25" material="robot_dark" contype="0" conaffinity="0"/>
      <geom type="box" pos="0.37 0 -0.20" size="0.025 0.025 0.25" material="robot_dark" contype="0" conaffinity="0"/>
    </body>

    <body name="tool" pos="0 0 0.42">
      <joint name="slide_x" type="slide" axis="1 0 0" range="-0.31 0.31"/>
      <joint name="slide_y" type="slide" axis="0 1 0" range="-0.24 0.24"/>
      <joint name="slide_z" type="slide" axis="0 0 1" range="-0.34 0"/>
      <geom name="carriage" type="box" pos="0 0 0.025" size="0.045 0.045 0.035" material="robot_blue" mass="1.2" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 -0.025" size="0.026 0.045" material="robot_dark" mass="0.25" contype="0" conaffinity="0"/>
      <site name="tcp" pos="0 0 -0.105" size="0.004" rgba="1 0.2 0.2 1"/>
      <camera name="wrist" pos="0 -0.065 -0.020" xyaxes="1 0 0 0 0.75 0.66" fovy="68"/>
      <body name="finger_left" pos="0.036 0 -0.095">
        <joint name="finger_left_joint" type="slide" axis="-1 0 0" range="0 0.020" damping="4"/>
        <geom name="finger_left_geom" type="box" size="0.006 0.018 0.042" material="finger" mass="0.09" priority="1" friction="{gripper_friction:.6f} 0.01 0.002"/>
      </body>
      <body name="finger_right" pos="-0.036 0 -0.095">
        <joint name="finger_right_joint" type="slide" axis="1 0 0" range="0 0.020" damping="4"/>
        <geom name="finger_right_geom" type="box" size="0.006 0.018 0.042" material="finger" mass="0.09" priority="1" friction="{gripper_friction:.6f} 0.01 0.002"/>
      </body>
    </body>

    <body name="object" pos="-0.14 -0.04 {0.031 + size:.6f}">
      <freejoint name="object_free"/>
      <geom name="object_geom" type="box" size="{size:.6f} {size:.6f} {size:.6f}" mass="{mass:.6f}" material="object" friction="{object_friction:.6f} 0.012 0.002"/>
      <site name="object_site" size="0.006" rgba="1 1 1 1"/>
    </body>
    <camera name="overview" pos="0.67 -0.78 0.70" xyaxes="0.76 0.65 0 -0.33 0.39 0.86" fovy="48"/>
    <camera name="operator" pos="0 -0.72 0.47" xyaxes="1 0 0 0 0.55 0.84" fovy="52"/>
    <body name="scene_camera_mount" pos="{params.camera_offset_x:.6f} {params.camera_offset_y:.6f} 0" euler="0 0 {camera_yaw:.6f}">
      <camera name="scene" pos="0 -0.72 0.47" xyaxes="1 0 0 0 0.55 0.84" fovy="52"/>
    </body>
  </worldbody>
  <actuator>
    <position name="x" joint="slide_x" kp="{kp_xy:.3f}" ctrllimited="true" ctrlrange="-0.31 0.31" forcelimited="true" forcerange="-220 220"/>
    <position name="y" joint="slide_y" kp="{kp_xy:.3f}" ctrllimited="true" ctrlrange="-0.24 0.24" forcelimited="true" forcerange="-220 220"/>
    <position name="z" joint="slide_z" kp="{kp_z:.3f}" ctrllimited="true" ctrlrange="-0.34 0" forcelimited="true" forcerange="-260 260"/>
    <position name="left" joint="finger_left_joint" kp="{kp_grip:.3f}" ctrllimited="true" ctrlrange="0 0.020" forcelimited="true" forcerange="-22 22"/>
    <position name="right" joint="finger_right_joint" kp="{kp_grip:.3f}" ctrllimited="true" ctrlrange="0 0.020" forcelimited="true" forcerange="-22 22"/>
  </actuator>
</mujoco>
""".strip()
