"""Launch the Dual-Taku Laundry Relay scene in the interactive MuJoCo viewer."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import mujoco
import numpy as np

from multi_taku.controller import TakuController
from multi_taku.coordinator import LaundryRelayCoordinator
from multi_taku.scene import compile_dual_taku


@dataclass
class DemoTargets:
    """Instantaneous world-frame targets for one Taku during the demo choreography."""

    base_pose: tuple[float, float, float]
    left_ee: np.ndarray
    right_ee: np.ndarray
    gaze_target: np.ndarray
    gripper_cmd: float


def _base_to_world(
    base_pose: tuple[float, float, float],
    local_xyz: tuple[float, float, float],
) -> np.ndarray:
    """Transform a point `(lx, ly, lz)` in a robot's base frame to world coordinates."""
    bx, by, byaw = base_pose
    c = math.cos(byaw)
    s = math.sin(byaw)
    lx, ly, lz = local_xyz
    return np.array(
        [bx + c * lx - s * ly, by + s * lx + c * ly, lz],
        dtype=np.float64,
    )


def _gaze_angle_error_deg(
    ctrl: TakuController, target_world: np.ndarray
) -> float:
    """Angular error in degrees between the robot's camera ray and `target_world`."""
    origin, look_dir = ctrl.gaze_ray
    vec = np.asarray(target_world, dtype=np.float64) - origin
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        return 0.0
    cos_ang = float(np.clip(np.dot(look_dir, vec / norm), -1.0, 1.0))
    return math.degrees(math.acos(cos_ang))


def step_demo_choreography(
    t: float,
    taku_1: TakuController,
    taku_2: TakuController,
) -> tuple[DemoTargets, DemoTargets]:
    """Compute and apply one synchronized 2-Taku demo control step at sim time `t`."""
    # Synchronized holonomic swerve: diagonal + anti-phase lateral slide while facing each other
    w_base = 2.0 * math.pi / 10.0
    diag = 0.16 * 0.5 * (1.0 - math.cos(w_base * t))
    lat = 0.26 * math.sin(w_base * t)

    x1, y1 = -0.90 + diag, lat
    x2, y2 = 0.90 - diag, -lat
    yaw1 = math.atan2(y2 - y1, x2 - x1)
    yaw2 = math.atan2(y1 - y2, x1 - x2)

    taku_1.track_base(x1, y1, yaw1, kp_xy=2.5, kp_yaw=3.0)
    taku_2.track_base(x2, y2, yaw2, kp_xy=2.5, kp_yaw=3.0)

    # Keep torsos upright at nominal home posture
    taku_1.set_torso(-0.15, 0.6, -0.45, 0.0)
    taku_2.set_torso(-0.15, 0.6, -0.45, 0.0)

    # Dual-arm reaching & gentle waving in each robot's live base frame
    w_arm = 2.0 * math.pi / 4.0
    reach = 0.5 * (1.0 - math.cos(w_arm * t))
    reach_alt = 0.5 * (1.0 - math.cos(w_arm * t + 0.6))

    lx = 0.26 + 0.08 * reach
    ly_spread = 0.22 + 0.04 * math.sin(w_arm * t)
    lz_l = 0.86 + 0.08 * reach
    lz_r = 0.86 + 0.08 * reach_alt

    t1_left = _base_to_world(taku_1.base_pose, (lx, ly_spread, lz_l))
    t1_right = _base_to_world(taku_1.base_pose, (lx, -ly_spread, lz_r))
    t2_left = _base_to_world(taku_2.base_pose, (lx, ly_spread, lz_r))
    t2_right = _base_to_world(taku_2.base_pose, (lx, -ly_spread, lz_l))

    taku_1.reach_ee(left_pos=t1_left, right_pos=t1_right, use_torso=False)
    taku_2.reach_ee(left_pos=t2_left, right_pos=t2_right, use_torso=False)

    # Smoothly open and close DynaClaw grippers (closed ~ -0.002 m, open ~ 0.030 m)
    grip_cmd = 0.014 + 0.016 * math.sin(2.0 * math.pi * t / 3.0)
    taku_1.set_grippers(grip_cmd, grip_cmd)
    taku_2.set_grippers(grip_cmd, grip_cmd)

    # Active 3-DoF neck gaze: each Taku tracks the other's head
    head_2 = taku_2.head_pos
    head_1 = taku_1.head_pos
    taku_1.look_at(head_2, gain=0.5)
    taku_2.look_at(head_1, gain=0.5)

    return (
        DemoTargets((x1, y1, yaw1), t1_left, t1_right, head_2, grip_cmd),
        DemoTargets((x2, y2, yaw2), t2_left, t2_right, head_1, grip_cmd),
    )


def _run_headless(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    steps: int,
    demo: bool,
) -> None:
    """Run headless physics simulation and print stability + tracking diagnostics."""
    if not demo:
        for _ in range(steps):
            mujoco.mj_step(model, data)
        for prefix in ("taku_1/", "taku_2/"):
            bid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}agv_base_link"
            )
            pos = data.xpos[bid]
            print(f"  {prefix}agv_base_link pos after {steps} steps: {pos.round(4)}")
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "laundry_basket")
        if bid >= 0:
            print(
                f"  laundry_basket pos after {steps} steps: {data.xpos[bid].round(4)}"
            )
        return

    taku_1 = TakuController(model, data, "taku_1/")
    taku_2 = TakuController(model, data, "taku_2/")
    controllers = (taku_1, taku_2)

    z_min = [math.inf, math.inf]
    z_max = [-math.inf, -math.inf]
    has_nonfinite = False
    control_decimation = 5  # 200 Hz controller at 1 kHz physics
    last_targets: tuple[DemoTargets, DemoTargets] | None = None

    for step in range(steps):
        if step % control_decimation == 0:
            last_targets = step_demo_choreography(data.time, taku_1, taku_2)
        mujoco.mj_step(model, data)

        for i, ctrl in enumerate(controllers):
            bz = ctrl.base_z
            if bz < z_min[i]:
                z_min[i] = bz
            if bz > z_max[i]:
                z_max[i] = bz

        if not (
            np.all(np.isfinite(data.qpos))
            and np.all(np.isfinite(data.qvel))
            and np.all(np.isfinite(data.ctrl))
        ):
            has_nonfinite = True
            print(f"ERROR: Non-finite state detected at step {step}!")
            break

    total_warnings = int(sum(w.number for w in data.warning))
    print(
        f"Demo headless verification ({steps} steps, t={data.time:.3f}s): "
        f"finite={not has_nonfinite}, physics_warnings={total_warnings}"
    )

    if last_targets is not None:
        for i, (ctrl, tgt) in enumerate(zip(controllers, last_targets)):
            bx, by, byaw = ctrl.base_pose
            tx, ty, tyaw = tgt.base_pose
            pos_err = math.hypot(tx - bx, ty - by)
            yaw_err = abs(math.atan2(math.sin(tyaw - byaw), math.cos(tyaw - byaw)))

            l_pos, _ = ctrl.ee_pose("left")
            r_pos, _ = ctrl.ee_pose("right")
            l_err = float(np.linalg.norm(tgt.left_ee - l_pos))
            r_err = float(np.linalg.norm(tgt.right_ee - r_pos))

            gaze_err_deg = _gaze_angle_error_deg(ctrl, tgt.gaze_target)
            gl, gr = ctrl.gripper_positions

            print(
                f"  {ctrl.prefix} "
                f"base=({bx:+.3f}, {by:+.3f}, {byaw:+.3f} rad) "
                f"target=({tx:+.3f}, {ty:+.3f}, {tyaw:+.3f} rad) "
                f"err=(pos={pos_err:.4f}m, yaw={yaw_err:.4f}rad) "
                f"z=[{z_min[i]:+.4f}, {z_max[i]:+.4f}]m"
            )
            print(
                f"    arms_err=(L={l_err:.4f}m, R={r_err:.4f}m) "
                f"gaze_err={gaze_err_deg:.2f}deg "
                f"grippers=(L={gl:+.4f}, R={gr:+.4f}, cmd={tgt.gripper_cmd:+.4f})m"
            )


def _run_headless_relay(model: mujoco.MjModel, data: mujoco.MjData, steps: int) -> None:
    """Run the full Dual-Taku Laundry Relay headlessly and print per-phase diagnostics."""
    taku_1 = TakuController(model, data, "taku_1/")
    taku_2 = TakuController(model, data, "taku_2/")
    coord = LaundryRelayCoordinator(model, data, taku_1, taku_2)
    last_phase = ""
    min_basket_z = math.inf
    max_basket_z = -math.inf

    for step in range(steps):
        status = coord.step()
        mujoco.mj_step(model, data)
        bz = float(status.basket_pos[2])
        min_basket_z = min(min_basket_z, bz)
        max_basket_z = max(max_basket_z, bz)
        if status.phase != last_phase:
            b = status.basket_pos
            p1 = taku_1.base_pose
            p2 = taku_2.base_pose
            print(
                f"  [t={status.total_time:5.2f}s] {status.phase:<18s} "
                f"basket=({b[0]:+.3f}, {b[1]:+.3f}, {b[2]:+.3f}) "
                f"t1=({p1[0]:+.2f},{p1[1]:+.2f},{p1[2]:+.2f}) "
                f"t2=({p2[0]:+.2f},{p2[1]:+.2f},{p2[2]:+.2f})"
            )
            last_phase = status.phase
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            print(f"ERROR: Non-finite state at step {step}!")
            break

    total_warnings = int(sum(w.number for w in data.warning))
    b = coord.basket_pos
    print(
        f"Relay summary ({steps} steps, t={data.time:.2f}s, phase={coord.phase}): "
        f"basket_final=({b[0]:+.3f}, {b[1]:+.3f}, {b[2]:+.3f}), "
        f"basket_z=[{min_basket_z:.3f}, {max_basket_z:.3f}], warnings={total_warnings}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Dual-Taku MuJoCo viewer")
    parser.add_argument(
        "--no-props",
        action="store_true",
        help="Spawn only the two Taku robots without the laundry bay props",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run synchronized 2-Taku holonomic swerve, dual-arm, gripper, and active gaze choreography",
    )
    parser.add_argument(
        "--relay",
        action="store_true",
        help="Run the full physical Dual-Taku Laundry Relay (pick, swerve, dual-grasp handoff, place)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier in the interactive viewer (default: 1.0 = real time)",
    )
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=0,
        help="If > 0, run this many headless physics steps and print stability diagnostics instead of opening the GUI",
    )
    args = parser.parse_args()

    layout = "relay" if args.relay else "facing"
    model, data = compile_dual_taku(include_laundry_bay=not args.no_props, layout=layout)
    model_name = model.names.split(b"\x00", 1)[0].decode()
    print(
        f"Compiled model '{model_name}': "
        f"nq={model.nq}, nv={model.nv}, nu={model.nu}, nbody={model.nbody}"
    )

    if args.headless_steps > 0:
        if args.relay:
            _run_headless_relay(model, data, args.headless_steps)
        else:
            _run_headless(model, data, args.headless_steps, demo=args.demo)
        return

    from mujoco import viewer as mj_viewer

    taku_1 = TakuController(model, data, "taku_1/") if (args.demo or args.relay) else None
    taku_2 = TakuController(model, data, "taku_2/") if (args.demo or args.relay) else None
    coord = (
        LaundryRelayCoordinator(model, data, taku_1, taku_2)
        if (args.relay and taku_1 is not None and taku_2 is not None)
        else None
    )
    control_decimation = 5
    step_count = 0

    with mj_viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.9]
        viewer.cam.distance = 4.4
        viewer.cam.azimuth = 105.0
        viewer.cam.elevation = -18.0

        dt = model.opt.timestep
        render_fps = 60.0
        steps_per_frame = max(1, int(round((1.0 / render_fps) / dt)))
        speed = max(0.05, float(args.speed))
        wall_start = time.perf_counter()
        sim_start = float(data.time)
        last_phase = ""

        while viewer.is_running():
            for _ in range(steps_per_frame):
                if coord is not None:
                    status = coord.step()
                    if status.phase != last_phase:
                        print(f"[t={status.total_time:5.2f}s] Phase -> {status.phase}")
                        last_phase = status.phase
                elif args.demo and taku_1 is not None and taku_2 is not None:
                    if step_count % control_decimation == 0:
                        step_demo_choreography(data.time, taku_1, taku_2)
                mujoco.mj_step(model, data)
                step_count += 1

            viewer.sync()
            target_wall = wall_start + (float(data.time) - sim_start) / speed
            remaining = target_wall - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
