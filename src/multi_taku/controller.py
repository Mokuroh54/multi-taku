"""Unified high-level controller for a single Dyna Taku robot in MuJoCo."""

from __future__ import annotations

import mujoco
import numpy as np

from multi_taku.ik import ActiveGaze, Side, TakuIK
from multi_taku.swerve import SwerveDrive


def _resolve_gripper(
    model: mujoco.MjModel,
    prefix: str,
    side: Side,
) -> tuple[int, int, float, float]:
    """Return (act_id, qpos_adr, low, high) for `<prefix>{side}_gripper_joint`."""
    act_name = f"{prefix}{side}_gripper_joint"
    jnt_name = f"{prefix}{side}_gripper_rear_joint"

    act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_name)
    if act_id < 0:
        raise KeyError(f"Gripper actuator not found in model: {act_name!r}")

    jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_name)
    if jnt_id < 0:
        raise KeyError(f"Gripper joint not found in model: {jnt_name!r}")

    qpos_adr = int(model.jnt_qposadr[jnt_id])
    lo, hi = float(model.jnt_range[jnt_id, 0]), float(model.jnt_range[jnt_id, 1])
    if model.actuator_ctrllimited[act_id]:
        c_lo, c_hi = (
            float(model.actuator_ctrlrange[act_id, 0]),
            float(model.actuator_ctrlrange[act_id, 1]),
        )
        lo = max(lo, c_lo)
        hi = min(hi, c_hi)

    return int(act_id), qpos_adr, lo, hi


class TakuController:
    """Unified interface combining swerve drive, dual-arm/torso IK, gaze, and grippers."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        prefix: str = "taku_1/",
        wheel_radius: float = 0.0625,
    ) -> None:
        self.model = model
        self.data = data
        self.prefix = prefix

        self.swerve = SwerveDrive(model, prefix=prefix, wheel_radius=wheel_radius)
        self.ik = TakuIK(model, prefix=prefix)
        self.gaze = ActiveGaze(model, prefix=prefix)

        (
            self.left_gripper_act_id,
            self.left_gripper_qpos_adr,
            self.left_gripper_low,
            self.left_gripper_high,
        ) = _resolve_gripper(model, prefix, "left")
        (
            self.right_gripper_act_id,
            self.right_gripper_qpos_adr,
            self.right_gripper_low,
            self.right_gripper_high,
        ) = _resolve_gripper(model, prefix, "right")

    @property
    def base_pose(self) -> tuple[float, float, float]:
        """World-frame `(x, y, yaw)` of `agv_base_link`."""
        return self.swerve.get_pose(self.data)

    @property
    def base_z(self) -> float:
        """World-frame Z height of `agv_base_link`."""
        return float(self.data.xpos[self.swerve.base_body_id, 2])

    @property
    def head_pos(self) -> np.ndarray:
        """World-frame 3D position of the head gaze origin."""
        return self.data.xpos[self.gaze.origin_body_id].copy()

    @property
    def gaze_ray(self) -> tuple[np.ndarray, np.ndarray]:
        """World-frame `(origin, unit_look_dir)` of the head camera."""
        return self.gaze.get_gaze_ray(self.data)

    @property
    def gripper_positions(self) -> tuple[float, float]:
        """Current `(left, right)` active finger joint positions in meters."""
        return (
            float(self.data.qpos[self.left_gripper_qpos_adr]),
            float(self.data.qpos[self.right_gripper_qpos_adr]),
        )

    def track_base(
        self,
        x: float,
        y: float,
        yaw: float,
        kp_xy: float = 1.6,
        kp_yaw: float = 2.0,
        max_v: float = 0.65,
        max_omega: float = 1.2,
    ) -> tuple[float, float]:
        """Drive the holonomic swerve base toward world pose `(x, y, yaw)`.

        Returns `(position_error_m, abs_yaw_error_rad)`.
        """
        return self.swerve.track_pose(
            self.data,
            target_x=x,
            target_y=y,
            target_yaw=yaw,
            kp_xy=kp_xy,
            kp_yaw=kp_yaw,
            max_v=max_v,
            max_omega=max_omega,
        )

    def set_base_vel(
        self,
        vx: float,
        vy: float,
        omega: float,
        deadband: float = 1e-3,
    ) -> None:
        """Command body-frame chassis velocity `(vx, vy, omega)` in m/s and rad/s."""
        self.swerve.set_velocity(self.data, vx, vy, omega, deadband=deadband)

    def reach_ee(
        self,
        left_pos: np.ndarray | None = None,
        left_rot: np.ndarray | None = None,
        right_pos: np.ndarray | None = None,
        right_rot: np.ndarray | None = None,
        use_torso: bool = False,
        damping: float = 0.08,
        pos_weight: float = 1.0,
        rot_weight: float = 0.35,
        posture_weight: float = 0.05,
        max_dq: float = 0.12,
    ) -> np.ndarray:
        """Step dual-arm (and optional torso) differential IK toward world targets."""
        return self.ik.solve_arms_step(
            self.data,
            left_pos=left_pos,
            left_rot=left_rot,
            right_pos=right_pos,
            right_rot=right_rot,
            use_torso=use_torso,
            damping=damping,
            pos_weight=pos_weight,
            rot_weight=rot_weight,
            posture_weight=posture_weight,
            max_dq=max_dq,
        )

    def set_torso(
        self,
        folding_low: float,
        folding_high: float,
        waist_pitch: float,
        waist_yaw: float = 0.0,
    ) -> None:
        """Directly command the 4-DoF torso actuators (clamped to joint limits)."""
        self.ik.set_torso(
            self.data,
            folding_low=folding_low,
            folding_high=folding_high,
            waist_pitch=waist_pitch,
            waist_yaw=waist_yaw,
        )

    def reset_ik(self, sync_from_data: bool = True) -> None:
        """Reset internal IK joint target buffers."""
        self.ik.reset(self.data if sync_from_data else None)

    def look_at(
        self,
        target_world: np.ndarray,
        gain: float = 1.0,
    ) -> tuple[float, float]:
        """Point the 3-DoF neck toward `target_world`; returns `(cmd_yaw, cmd_pitch)`."""
        return self.gaze.look_at(self.data, target_world, gain=gain)

    def set_grippers(
        self,
        left: float | None = None,
        right: float | None = None,
    ) -> tuple[float, float]:
        """Command DynaClaw parallel grippers (clamped to `finger_joint_active` range).

        Convention: ~0.0 = closed, -0.005 = tight pinch, 0.03 = wide open
        (joint limits: [-0.0055, 0.0345] m).
        Returns the applied `(left_cmd, right_cmd)` control targets.
        """
        if left is not None:
            left_cmd = float(
                np.clip(left, self.left_gripper_low, self.left_gripper_high)
            )
            self.data.ctrl[self.left_gripper_act_id] = left_cmd
        else:
            left_cmd = float(self.data.ctrl[self.left_gripper_act_id])

        if right is not None:
            right_cmd = float(
                np.clip(right, self.right_gripper_low, self.right_gripper_high)
            )
            self.data.ctrl[self.right_gripper_act_id] = right_cmd
        else:
            right_cmd = float(self.data.ctrl[self.right_gripper_act_id])

        return left_cmd, right_cmd

    def ee_pose(self, side: Side) -> tuple[np.ndarray, np.ndarray]:
        """Return `(pos_3, rot_3x3)` of `<prefix>{side}_ee_fk_target_frame` in world frame."""
        return self.ik.get_ee_pose(self.data, side)

    def pinch_pos(self, side: Side) -> np.ndarray:
        """Return world-frame midpoint of the `<prefix>{side}` gripper fingertips."""
        return self.ik.get_pinch_pos(self.data, side)
