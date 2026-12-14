"""MjSpec scene builder for Dual-Taku Laundry Relay in MuJoCo."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TAKU_XML = REPO_ROOT / "assets" / "dyna_taku" / "taku.xml"

# Official home joint targets from dyna_taku/taku.xml
HOME_JOINTS: dict[str, float] = {
    "folding_low_joint": -0.15,
    "folding_high_joint": 0.6,
    "waist_pitch_joint": -0.45,
    "left_gripper_front_joint": -0.01,
    "left_gripper_rear_joint": 0.01,
    "right_gripper_front_joint": -0.01,
    "right_gripper_rear_joint": 0.01,
}

HOME_CTRL: dict[str, float] = {
    "folding_low_joint": -0.15,
    "folding_high_joint": 0.6,
    "waist_pitch_joint": -0.45,
    "left_gripper_joint": 0.01,
    "right_gripper_joint": 0.01,
}


def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def _add_laundry_bay(spec: mujoco.MjSpec) -> None:
    """Add left washer counter, right dryer/shelf, and a 4-handle laundry basket."""
    # Materials
    m_washer = spec.add_material(name="washer_mat", rgba=[0.90, 0.92, 0.95, 1.0])
    m_washer.shininess = 0.4
    m_washer.specular = 0.3

    m_accent = spec.add_material(name="station_accent", rgba=[0.24, 0.28, 0.34, 1.0])
    m_accent.shininess = 0.3

    m_basket = spec.add_material(name="basket_mat", rgba=[0.88, 0.86, 0.82, 1.0])
    m_basket.shininess = 0.18

    m_handle = spec.add_material(name="handle_mat", rgba=[0.30, 0.34, 0.39, 1.0])
    m_handle.shininess = 0.30

    m_towel_a = spec.add_material(name="towel_blue", rgba=[0.32, 0.58, 0.78, 1.0])
    m_towel_b = spec.add_material(name="towel_coral", rgba=[0.86, 0.48, 0.40, 1.0])
    m_towel_c = spec.add_material(name="towel_cream", rgba=[0.93, 0.90, 0.82, 1.0])
    m_towel_d = spec.add_material(name="towel_sage", rgba=[0.52, 0.69, 0.60, 1.0])

    m_chrome = spec.add_material(name="chrome_mat", rgba=[0.78, 0.81, 0.85, 1.0])
    m_chrome.specular = 0.75
    m_chrome.shininess = 0.85
    m_chrome.metallic = 0.6

    m_glass = spec.add_material(name="porthole_glass", rgba=[0.11, 0.15, 0.20, 1.0])
    m_glass.specular = 0.85
    m_glass.shininess = 0.9

    m_led_green = spec.add_material(name="led_green", rgba=[0.22, 0.88, 0.48, 1.0])
    m_led_green.emission = 0.8

    m_led_cyan = spec.add_material(name="led_cyan", rgba=[0.20, 0.78, 0.95, 1.0])
    m_led_cyan.emission = 0.8

    m_wall_upper = spec.add_material(name="wall_upper", rgba=[0.93, 0.92, 0.89, 1.0])
    m_wall_upper.shininess = 0.08
    m_wall_lower = spec.add_material(name="wall_lower", rgba=[0.66, 0.75, 0.80, 1.0])
    m_wall_lower.shininess = 0.12
    m_trim = spec.add_material(name="wall_trim", rgba=[0.97, 0.97, 0.96, 1.0])
    m_wood = spec.add_material(name="wood_counter", rgba=[0.80, 0.68, 0.54, 1.0])
    m_wood.shininess = 0.25
    m_mat_zone = spec.add_material(name="handoff_mat", rgba=[0.55, 0.65, 0.71, 1.0])
    m_mat_zone.shininess = 0.1

    # Left station: Washer / pickup counter (top surface at z = 0.72)
    washer = spec.worldbody.add_body(name="washer_station", pos=[-1.85, 0.0, 0.0])
    washer.add_geom(
        name="washer_body",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.35, 0.45, 0.36],
        pos=[0.0, 0.0, 0.36],
        material="washer_mat",
    )
    washer.add_geom(
        name="washer_door_bezel",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.20, 0.016, 0.0],
        pos=[0.35, 0.0, 0.34],
        quat=[0.7071068, 0.0, 0.7071068, 0.0],
        material="chrome_mat",
        contype=0,
        conaffinity=0,
    )
    washer.add_geom(
        name="washer_door_glass",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.155, 0.020, 0.0],
        pos=[0.352, 0.0, 0.34],
        quat=[0.7071068, 0.0, 0.7071068, 0.0],
        material="porthole_glass",
        contype=0,
        conaffinity=0,
    )
    washer.add_geom(
        name="washer_panel",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.012, 0.40, 0.055],
        pos=[0.35, 0.0, 0.64],
        material="station_accent",
        contype=0,
        conaffinity=0,
    )
    washer.add_geom(
        name="washer_led",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.014, 0.035, 0.010],
        pos=[0.352, -0.26, 0.64],
        material="led_green",
        contype=0,
        conaffinity=0,
    )

    # Right station: Dryer / folding counter (top surface at z = 0.66, center at x = 1.72, front at x = 1.47)
    dryer = spec.worldbody.add_body(name="dryer_station", pos=[1.72, 0.0, 0.0])
    dryer.add_geom(
        name="dryer_body",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.25, 0.45, 0.33],
        pos=[0.0, 0.0, 0.33],
        material="washer_mat",
    )
    dryer.add_geom(
        name="dryer_door_bezel",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.185, 0.016, 0.0],
        pos=[-0.25, 0.0, 0.31],
        quat=[0.7071068, 0.0, 0.7071068, 0.0],
        material="chrome_mat",
        contype=0,
        conaffinity=0,
    )
    dryer.add_geom(
        name="dryer_door_glass",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.145, 0.020, 0.0],
        pos=[-0.252, 0.0, 0.31],
        quat=[0.7071068, 0.0, 0.7071068, 0.0],
        material="porthole_glass",
        contype=0,
        conaffinity=0,
    )
    dryer.add_geom(
        name="dryer_panel",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.012, 0.40, 0.050],
        pos=[-0.25, 0.0, 0.585],
        material="station_accent",
        contype=0,
        conaffinity=0,
    )
    dryer.add_geom(
        name="dryer_led",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.014, 0.035, 0.010],
        pos=[-0.252, 0.26, 0.585],
        material="led_cyan",
        contype=0,
        conaffinity=0,
    )

    # Purely visual commercial laundromat backdrop behind +Y (contype=0, conaffinity=0)
    backdrop = spec.worldbody.add_body(name="laundromat_backdrop", pos=[0.0, 0.0, 0.0])
    # Subtle center handoff floor mat
    backdrop.add_geom(
        name="handoff_zone_mat",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.82, 0.58, 0.0015],
        pos=[0.0, 0.0, 0.0015],
        material="handoff_mat",
        contype=0,
        conaffinity=0,
    )
    # Two-tone back wall at y = +1.85 m
    backdrop.add_geom(
        name="back_wall_lower",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[5.0, 0.05, 0.55],
        pos=[0.0, 1.85, 0.55],
        material="wall_lower",
        contype=0,
        conaffinity=0,
    )
    backdrop.add_geom(
        name="back_wall_upper",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[5.0, 0.05, 1.15],
        pos=[0.0, 1.85, 2.25],
        material="wall_upper",
        contype=0,
        conaffinity=0,
    )
    backdrop.add_geom(
        name="back_wall_trim",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[5.0, 0.065, 0.025],
        pos=[0.0, 1.84, 1.10],
        material="wall_trim",
        contype=0,
        conaffinity=0,
    )
    backdrop.add_geom(
        name="back_wall_baseboard",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[5.0, 0.065, 0.055],
        pos=[0.0, 1.84, 0.055],
        material="wall_trim",
        contype=0,
        conaffinity=0,
    )
    # Continuous wood folding counter over the background washer bank
    backdrop.add_geom(
        name="back_folding_counter",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[2.35, 0.38, 0.025],
        pos=[0.0, 1.42, 1.075],
        material="wood_counter",
        contype=0,
        conaffinity=0,
    )
    # Overhead floating shelf with folded towel stacks
    backdrop.add_geom(
        name="back_upper_shelf",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[2.10, 0.18, 0.020],
        pos=[0.0, 1.64, 1.82],
        material="wood_counter",
        contype=0,
        conaffinity=0,
    )
    # Row of 4 commercial front-load washer/dryers along the back wall
    for idx, mx in enumerate((-1.65, -0.55, 0.55, 1.65)):
        backdrop.add_geom(
            name=f"bg_machine_{idx}_body",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.46, 0.34, 0.525],
            pos=[mx, 1.44, 0.525],
            material="washer_mat",
            contype=0,
            conaffinity=0,
        )
        backdrop.add_geom(
            name=f"bg_machine_{idx}_bezel",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.27, 0.018, 0.0],
            pos=[mx, 1.10, 0.49],
            quat=[0.7071068, 0.7071068, 0.0, 0.0],
            material="chrome_mat",
            contype=0,
            conaffinity=0,
        )
        backdrop.add_geom(
            name=f"bg_machine_{idx}_glass",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.21, 0.022, 0.0],
            pos=[mx, 1.096, 0.49],
            quat=[0.7071068, 0.7071068, 0.0, 0.0],
            material="porthole_glass",
            contype=0,
            conaffinity=0,
        )
        backdrop.add_geom(
            name=f"bg_machine_{idx}_panel",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.42, 0.012, 0.070],
            pos=[mx, 1.10, 0.94],
            material="station_accent",
            contype=0,
            conaffinity=0,
        )
        backdrop.add_geom(
            name=f"bg_machine_{idx}_led",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.045, 0.014, 0.012],
            pos=[mx + 0.27, 1.096, 0.94],
            material="led_green" if idx % 2 == 0 else "led_cyan",
            contype=0,
            conaffinity=0,
        )
    # Neat folded towel stacks on the background folding counter & upper shelf
    for s_idx, (sx, sy, sz, mats) in enumerate(
        [
            (-1.85, 1.40, 1.10, ("towel_cream", "towel_blue", "towel_sage")),
            (1.85, 1.40, 1.10, ("towel_coral", "towel_cream", "towel_blue")),
            (-1.10, 1.62, 1.84, ("towel_blue", "towel_cream", "towel_coral")),
            (0.00, 1.62, 1.84, ("towel_sage", "towel_cream", "towel_sage")),
            (1.10, 1.62, 1.84, ("towel_coral", "towel_blue", "towel_cream")),
        ]
    ):
        for t_idx, mat in enumerate(mats):
            backdrop.add_geom(
                name=f"bg_towel_{s_idx}_{t_idx}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.16, 0.12, 0.026],
                pos=[sx, sy, sz + 0.026 + t_idx * 0.054],
                material=mat,
                contype=0,
                conaffinity=0,
            )

    # Laundry basket on top of the left washer counter (z_bottom = 0.72)
    # Dimensions: 0.30 (X) x 0.42 (Y) x 0.13 (Z), with 4 COM-centered top-rim grasp rails:
    # inner pair (y = +/-0.105) for Taku 1, outer pair (y = +/-0.205) for Taku 2.
    basket = spec.worldbody.add_body(name="laundry_basket", pos=[-1.55, 0.0, 0.72])
    basket.add_freejoint(name="laundry_basket_freejoint")

    wall_t = 0.010
    hx, hy, hz = 0.16, 0.29, 0.065
    # Bottom plate
    basket.add_geom(
        name="basket_bottom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[hx, hy, wall_t],
        pos=[0.0, 0.0, wall_t],
        mass=0.10,
        material="basket_mat",
        friction=[1.2, 0.01, 0.001],
    )
    # Four walls
    for name, size, pos in [
        ("basket_wall_px", [wall_t, hy, hz], [hx - wall_t, 0.0, hz + wall_t]),
        ("basket_wall_nx", [wall_t, hy, hz], [-(hx - wall_t), 0.0, hz + wall_t]),
        ("basket_wall_py", [hx, wall_t, hz], [0.0, hy - wall_t, hz + wall_t]),
        ("basket_wall_ny", [hx, wall_t, hz], [0.0, -(hy - wall_t), hz + wall_t]),
    ]:
        basket.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=size,
            pos=pos,
            mass=0.035,
            material="basket_mat",
            friction=[1.2, 0.01, 0.001],
        )

    # 4 raised top-rim grasp rails (physics collision geoms)
    # T1 inner handles at [+0.04, +/-0.12]; T2 outer handles at [-0.07, +/-0.28]
    rail_z = 2.0 * hz + wall_t + 0.030  # center at z = 0.170 above basket bottom
    for name, pos in [
        ("handle_t1_left", [0.04, -0.12, rail_z]),
        ("handle_t1_right", [0.04, 0.12, rail_z]),
        ("handle_t2_left", [-0.07, 0.28, rail_z]),
        ("handle_t2_right", [-0.07, -0.28, rail_z]),
    ]:
        basket.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.060, 0.018, 0.030],
            pos=pos,
            mass=0.02,
            material="handle_mat",
            friction=[2.0, 0.02, 0.002],
        )

    # Purely visual structural details (contype=0, conaffinity=0, mass=0) so the tote
    # looks like a real commercial linen caddy with zero floating parts:
    rim_top_z = 2.0 * hz + wall_t  # 0.140
    # 1) Molded charcoal top rim collar around all 4 walls
    for rname, rsize, rpos in [
        ("rim_px", [0.014, hy + 0.004, 0.010], [hx - wall_t, 0.0, rim_top_z]),
        ("rim_nx", [0.014, hy + 0.004, 0.010], [-(hx - wall_t), 0.0, rim_top_z]),
        ("rim_py", [hx + 0.004, 0.014, 0.010], [0.0, hy - wall_t, rim_top_z]),
        ("rim_ny", [hx + 0.004, 0.014, 0.010], [0.0, -(hy - wall_t), rim_top_z]),
    ]:
        basket.add_geom(
            name=rname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=rsize,
            pos=rpos,
            mass=0.0,
            material="handle_mat",
            contype=0,
            conaffinity=0,
        )
    # 2) Twin anchored longitudinal top carry handles spanning front-to-back at y = +/-0.12
    for side_tag, y_val in (("l", -0.12), ("r", 0.12)):
        # Continuous top bar bridging front & back rim walls
        basket.add_geom(
            name=f"carry_bar_{side_tag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[hx - wall_t, 0.014, 0.016],
            pos=[0.0, y_val, rail_z + 0.008],
            mass=0.0,
            material="handle_mat",
            contype=0,
            conaffinity=0,
        )
        # Front & back vertical stanchion posts anchoring the handle bar to the rim
        for end_tag, x_val in (("f", hx - wall_t), ("b", -(hx - wall_t))):
            basket.add_geom(
                name=f"carry_post_{side_tag}_{end_tag}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.014, 0.014, 0.025],
                pos=[x_val, y_val, rim_top_z + 0.020],
                mass=0.0,
                material="handle_mat",
                contype=0,
                conaffinity=0,
            )
    # 3) Visual outer side-handle bolsters connecting outer grasp rails flush to side rims
    for side_tag, y_val in (("l", 0.28), ("r", -0.28)):
        basket.add_geom(
            name=f"outer_bar_{side_tag}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.11, 0.015, 0.016],
            pos=[-0.03, y_val, rail_z + 0.008],
            mass=0.0,
            material="handle_mat",
            contype=0,
            conaffinity=0,
        )
        for end_tag, x_val in (("f", 0.07), ("b", -0.13)):
            basket.add_geom(
                name=f"outer_post_{side_tag}_{end_tag}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.014, 0.015, 0.024],
                pos=[x_val, y_val, rim_top_z + 0.018],
                mass=0.0,
                material="handle_mat",
                contype=0,
                conaffinity=0,
            )

    # Folded towels inside the basket (2 original inertial blocks + 2 visual stacks filling the tote)
    basket.add_geom(
        name="towel_1",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.10, 0.09, 0.020],
        pos=[-0.01, 0.01, 0.038],
        mass=0.03,
        material="towel_blue",
    )
    basket.add_geom(
        name="towel_2",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.09, 0.08, 0.020],
        pos=[0.01, -0.01, 0.078],
        mass=0.03,
        material="towel_coral",
    )
    for vname, vsize, vpos, vmat in [
        ("towel_vis_l1", [0.11, 0.08, 0.022], [0.0, -0.17, 0.042], "towel_cream"),
        ("towel_vis_l2", [0.10, 0.075, 0.022], [-0.01, -0.17, 0.086], "towel_sage"),
        ("towel_vis_r1", [0.11, 0.08, 0.022], [0.0, 0.17, 0.042], "towel_coral"),
        ("towel_vis_r2", [0.10, 0.075, 0.022], [0.01, 0.17, 0.086], "towel_cream"),
    ]:
        basket.add_geom(
            name=vname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=vsize,
            pos=vpos,
            mass=0.0,
            material=vmat,
            contype=0,
            conaffinity=0,
        )


def build_dual_taku_spec(
    include_laundry_bay: bool = True,
    layout: str = "facing",
) -> mujoco.MjSpec:
    """Compose a MuJoCo MjSpec with two Dyna Taku robots."""
    if not TAKU_XML.exists():
        raise FileNotFoundError(
            f"dyna_taku not found at {TAKU_XML}. Run `uv run python scripts/fetch_assets.py` first."
        )

    spec = mujoco.MjSpec()
    spec.modelname = "dual_taku_laundry_relay"

    # Match dyna_taku solver options (MjSpec.attach does not copy child <option>)
    spec.option.timestep = 0.001
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.tolerance = 1e-10

    # Studio visuals
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.specular = [0.3, 0.3, 0.3]
    spec.visual.global_.azimuth = 125.0
    spec.visual.global_.elevation = -20.0
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080

    # Skybox & floor
    sky = spec.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.80, 0.84, 0.88],
        rgb2=[0.95, 0.96, 0.98],
        width=512,
        height=3072,
    )
    _ = sky

    floor_tex = spec.add_texture(
        name="floor_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.84, 0.84, 0.82],
        rgb2=[0.79, 0.80, 0.78],
        width=512,
        height=512,
    )
    _ = floor_tex

    floor_mat = spec.add_material(name="floor")
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_grid"
    floor_mat.texrepeat = [16.0, 16.0]
    floor_mat.specular = 0.15
    floor_mat.shininess = 0.25
    floor_mat.reflectance = 0.05

    spec.worldbody.add_light(
        name="key",
        pos=[2.5, -3.0, 4.5],
        dir=[-0.45, 0.55, -1.0],
        diffuse=[0.85, 0.85, 0.85],
    )
    spec.worldbody.add_light(
        name="fill",
        pos=[-2.0, 3.0, 3.5],
        dir=[0.3, -0.6, -1.0],
        diffuse=[0.35, 0.35, 0.38],
        specular=[0.1, 0.1, 0.1],
        castshadow=False,
    )
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.05],
        material="floor",
    )

    if include_laundry_bay:
        _add_laundry_bay(spec)

    # Attach two Takus
    if layout == "relay":
        t1_pos, t1_yaw = [-1.11, 0.0, 0.0], math.pi
        t2_pos, t2_yaw = [1.00, -0.30, 0.0], math.pi
    else:
        t1_pos, t1_yaw = [-0.90, 0.0, 0.0], 0.0
        t2_pos, t2_yaw = [0.90, 0.0, 0.0], math.pi

    taku_1_spec = mujoco.MjSpec.from_file(str(TAKU_XML))
    frame_1 = spec.worldbody.add_frame(
        name="taku_1_spawn",
        pos=t1_pos,
        quat=_yaw_quat(t1_yaw),
    )
    spec.attach(taku_1_spec, prefix="taku_1/", frame=frame_1)

    taku_2_spec = mujoco.MjSpec.from_file(str(TAKU_XML))
    frame_2 = spec.worldbody.add_frame(
        name="taku_2_spawn",
        pos=t2_pos,
        quat=_yaw_quat(t2_yaw),
    )
    spec.attach(taku_2_spec, prefix="taku_2/", frame=frame_2)

    return spec


def compile_dual_taku(
    include_laundry_bay: bool = True,
    layout: str = "facing",
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Compile the dual-Taku scene and initialize both robots in their home pose."""
    spec = build_dual_taku_spec(include_laundry_bay=include_laundry_bay, layout=layout)
    model = spec.compile()
    data = mujoco.MjData(model)
    reset_to_home(model, data)
    return model, data


def reset_to_home(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    prefixes: tuple[str, ...] = ("taku_1/", "taku_2/"),
) -> None:
    """Reset simulation state and set each Taku's joints & actuators to home."""
    mujoco.mj_resetData(model, data)
    for prefix in prefixes:
        for jname, val in HOME_JOINTS.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{jname}")
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = val
        for aname, val in HOME_CTRL.items():
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{aname}")
            if aid >= 0:
                data.ctrl[aid] = val
    mujoco.mj_forward(model, data)
