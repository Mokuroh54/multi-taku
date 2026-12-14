"""Whole-body / dual-arm differential IK and active 3-DoF neck gaze for Dyna Taku."""

from __future__ import annotations

import math
from typing import Literal

import mujoco
import numpy as np

Side = Literal["left", "right"]

TORSO_JOINTS: tuple[str, ...] = (
    "folding_low_joint",
    "folding_high_joint",
    "waist_pitch_joint",
    "waist_yaw_joint",
)

LEFT_ARM_JOINTS: tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_yaw_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
)

RIGHT_ARM_JOINTS: tuple[str, ...] = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
)

HEAD_JOINTS: tuple[str, ...] = (
    "head_yaw_joint",
    "head_pitch_joint",
    "head_roll_joint",
)

# Home torso posture and natural bent-elbow preference for nullspace regularization.
_DEFAULT_TORSO_NOMINAL = np.array([-0.15, 0.6, -0.45, 0.0], dtype=np.float64)
_DEFAULT_ARM_NOMINAL = np.array([-0.25, 0.0, 0.0, -1.0, 0.0, 0.2, 0.0], dtype=np.float64)


def _resolve_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise KeyError(f"MuJoCo object not found: {name!r} (type={obj_type})")
    return int(obj_id)


def _resolve_joint_group(
    model: mujoco.MjModel,
    prefix: str,
    joint_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (qpos_ids, dof_ids, act_ids, range_low, range_high) for a joint group."""
    n = len(joint_names)
    qpos_ids = np.empty(n, dtype=np.int32)
    dof_ids = np.empty(n, dtype=np.int32)
    act_ids = np.empty(n, dtype=np.int32)
    low = np.empty(n, dtype=np.float64)
    high = np.empty(n, dtype=np.float64)

    for i, jname in enumerate(joint_names):
        full = f"{prefix}{jname}"
        jid = _resolve_id(model, mujoco.mjtObj.mjOBJ_JOINT, full)
        aid = _resolve_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, full)
        qpos_ids[i] = model.jnt_qposadr[jid]
        dof_ids[i] = model.jnt_dofadr[jid]
        act_ids[i] = aid

        j_lo, j_hi = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
        if model.actuator_ctrllimited[aid]:
            c_lo, c_hi = (
                float(model.actuator_ctrlrange[aid, 0]),
                float(model.actuator_ctrlrange[aid, 1]),
            )
            j_lo = max(j_lo, c_lo)
            j_hi = min(j_hi, c_hi)
        low[i] = j_lo
        high[i] = j_hi

    return qpos_ids, dof_ids, act_ids, low, high


class TakuIK:
    """Whole-body / dual-arm + torso damped least-squares differential IK for Dyna Taku."""

    def __init__(self, model: mujoco.MjModel, prefix: str = "taku_1/") -> None:
        self.model = model
        self.prefix = prefix

        (
            self.torso_qpos_ids,
            self.torso_dof_ids,
            self.torso_act_ids,
            self.torso_low,
            self.torso_high,
        ) = _resolve_joint_group(model, prefix, TORSO_JOINTS)

        (
            self.left_qpos_ids,
            self.left_dof_ids,
            self.left_act_ids,
            self.left_low,
            self.left_high,
        ) = _resolve_joint_group(model, prefix, LEFT_ARM_JOINTS)

        (
            self.right_qpos_ids,
            self.right_dof_ids,
            self.right_act_ids,
            self.right_low,
            self.right_high,
        ) = _resolve_joint_group(model, prefix, RIGHT_ARM_JOINTS)

        # End-effector and fingertip sites
        self.ee_site_ids: dict[str, int] = {
            "left": _resolve_id(
                model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}left_ee_fk_target_frame"
            ),
            "right": _resolve_id(
                model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}right_ee_fk_target_frame"
            ),
        }
        self.tip_site_ids: dict[str, tuple[int, int]] = {
            "left": (
                _resolve_id(
                    model,
                    mujoco.mjtObj.mjOBJ_SITE,
                    f"{prefix}left_gripper_front_tip_frame",
                ),
                _resolve_id(
                    model,
                    mujoco.mjtObj.mjOBJ_SITE,
                    f"{prefix}left_gripper_rear_tip_frame",
                ),
            ),
            "right": (
                _resolve_id(
                    model,
                    mujoco.mjtObj.mjOBJ_SITE,
                    f"{prefix}right_gripper_front_tip_frame",
                ),
                _resolve_id(
                    model,
                    mujoco.mjtObj.mjOBJ_SITE,
                    f"{prefix}right_gripper_rear_tip_frame",
                ),
            ),
        }

        # Nominal posture targets per joint group
        self.torso_nominal = np.clip(
            _DEFAULT_TORSO_NOMINAL.copy(), self.torso_low, self.torso_high
        )
        self.left_nominal = np.clip(
            _DEFAULT_ARM_NOMINAL.copy(), self.left_low, self.left_high
        )
        self.right_nominal = np.clip(
            _DEFAULT_ARM_NOMINAL.copy(), self.right_low, self.right_high
        )

        # Internal smooth kinematic target buffers (lazily initialized from data.qpos)
        self._q_target_torso: np.ndarray | None = None
        self._q_target_left: np.ndarray | None = None
        self._q_target_right: np.ndarray | None = None

        # Pre-allocated scratch MjData and buffers for kinematic IK, Jacobians, and quats
        self._ik_data = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        self._quat_cur = np.zeros(4, dtype=np.float64)
        self._quat_des = np.zeros(4, dtype=np.float64)
        self._rot_err_local = np.zeros(3, dtype=np.float64)

    def reset(self, data: mujoco.MjData | None = None) -> None:
        """Reset internal joint targets (optionally syncing from `data.qpos`)."""
        if data is None:
            self._q_target_torso = None
            self._q_target_left = None
            self._q_target_right = None
        else:
            self._q_target_torso = np.clip(
                data.qpos[self.torso_qpos_ids], self.torso_low, self.torso_high
            )
            self._q_target_left = np.clip(
                data.qpos[self.left_qpos_ids], self.left_low, self.left_high
            )
            self._q_target_right = np.clip(
                data.qpos[self.right_qpos_ids], self.right_low, self.right_high
            )

    def _validate_side(self, side: str) -> str:
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        return side

    def get_ee_pose(
        self, data: mujoco.MjData, side: Side
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(pos_3, rot_3x3)` of `<prefix>{side}_ee_fk_target_frame` in world frame."""
        side = self._validate_side(side)
        sid = self.ee_site_ids[side]
        pos = data.site_xpos[sid].copy()
        rot = data.site_xmat[sid].reshape(3, 3).copy()
        return pos, rot

    def get_pinch_pos(self, data: mujoco.MjData, side: Side) -> np.ndarray:
        """Return world-frame midpoint of front and rear fingertip sites."""
        side = self._validate_side(side)
        front_id, rear_id = self.tip_site_ids[side]
        return 0.5 * (data.site_xpos[front_id] + data.site_xpos[rear_id])

    def set_torso(
        self,
        data: mujoco.MjData,
        folding_low: float,
        folding_high: float,
        waist_pitch: float,
        waist_yaw: float = 0.0,
    ) -> None:
        """Directly command the 4-DoF torso position actuators (clamped to joint limits)."""
        target = np.array(
            [folding_low, folding_high, waist_pitch, waist_yaw], dtype=np.float64
        )
        target = np.clip(target, self.torso_low, self.torso_high)
        self._q_target_torso = target.copy()
        data.ctrl[self.torso_act_ids] = target

    def _compute_rot_error_world(
        self, cur_rot: np.ndarray, target_rot: np.ndarray
    ) -> np.ndarray:
        """Compute 3D world-frame axis-angle orientation error from `cur_rot` to `target_rot`."""
        mujoco.mju_mat2Quat(self._quat_cur, np.ascontiguousarray(cur_rot).ravel())
        mujoco.mju_mat2Quat(self._quat_des, np.ascontiguousarray(target_rot).ravel())
        # mju_subQuat returns log(q_cur^{-1} * q_des) in the current body frame;
        # rotate into world frame to match mj_jacSite's world-frame angular Jacobian.
        mujoco.mju_subQuat(self._rot_err_local, self._quat_des, self._quat_cur)
        return cur_rot @ self._rot_err_local

    def solve_arms_step(
        self,
        data: mujoco.MjData,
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
        """Run one differential IK step and write clamped joint targets to `data.ctrl`.

        Only the active arm(s) (and optionally the 4 torso DoFs) are included in the
        Jacobian columns, excluding the floating base and any other robot's DoFs.
        Returns the applied joint increment vector `dq` for the active DoFs.
        """
        use_left = left_pos is not None or left_rot is not None
        use_right = right_pos is not None or right_rot is not None
        if not use_left and not use_right:
            return np.zeros(0, dtype=np.float64)

        # Lazily initialize internal targets from current joint positions
        if use_torso and self._q_target_torso is None:
            self._q_target_torso = np.clip(
                data.qpos[self.torso_qpos_ids], self.torso_low, self.torso_high
            )
        if use_left and self._q_target_left is None:
            self._q_target_left = np.clip(
                data.qpos[self.left_qpos_ids], self.left_low, self.left_high
            )
        if use_right and self._q_target_right is None:
            self._q_target_right = np.clip(
                data.qpos[self.right_qpos_ids], self.right_low, self.right_high
            )

        # Assemble active DoF columns in order: [torso?, left?, right?]
        qpos_parts: list[np.ndarray] = []
        dof_parts: list[np.ndarray] = []
        act_parts: list[np.ndarray] = []
        low_parts: list[np.ndarray] = []
        high_parts: list[np.ndarray] = []
        nom_parts: list[np.ndarray] = []
        tgt_parts: list[np.ndarray] = []
        slices: list[tuple[str, slice]] = []
        offset = 0

        if use_torso:
            n = len(self.torso_dof_ids)
            qpos_parts.append(self.torso_qpos_ids)
            dof_parts.append(self.torso_dof_ids)
            act_parts.append(self.torso_act_ids)
            low_parts.append(self.torso_low)
            high_parts.append(self.torso_high)
            nom_parts.append(self.torso_nominal)
            tgt_parts.append(self._q_target_torso)
            slices.append(("torso", slice(offset, offset + n)))
            offset += n

        if use_left:
            n = len(self.left_dof_ids)
            qpos_parts.append(self.left_qpos_ids)
            dof_parts.append(self.left_dof_ids)
            act_parts.append(self.left_act_ids)
            low_parts.append(self.left_low)
            high_parts.append(self.left_high)
            nom_parts.append(self.left_nominal)
            tgt_parts.append(self._q_target_left)
            slices.append(("left", slice(offset, offset + n)))
            offset += n

        if use_right:
            n = len(self.right_dof_ids)
            qpos_parts.append(self.right_qpos_ids)
            dof_parts.append(self.right_dof_ids)
            act_parts.append(self.right_act_ids)
            low_parts.append(self.right_low)
            high_parts.append(self.right_high)
            nom_parts.append(self.right_nominal)
            tgt_parts.append(self._q_target_right)
            slices.append(("right", slice(offset, offset + n)))
            offset += n

        active_qpos = np.concatenate(qpos_parts)
        active_dof = np.concatenate(dof_parts)
        active_act = np.concatenate(act_parts)
        active_low = np.concatenate(low_parts)
        active_high = np.concatenate(high_parts)
        q_nom = np.concatenate(nom_parts)
        q_target = np.concatenate(tgt_parts)
        n_dof = len(active_dof)

        # Evaluate kinematics & site Jacobians at the internal kinematic target q_target
        # (with the robot's live floating-base & non-active joint states copied from data).
        # This avoids actuator phase-lag windup and oscillation across control frequencies.
        self._ik_data.qpos[:] = data.qpos[:]
        self._ik_data.qpos[active_qpos] = q_target
        mujoco.mj_kinematics(self.model, self._ik_data)
        mujoco.mj_comPos(self.model, self._ik_data)

        # Build stacked task Jacobian J, error e, and diagonal weight vector w
        j_rows: list[np.ndarray] = []
        e_rows: list[np.ndarray] = []
        w_rows: list[np.ndarray] = []

        for side, t_pos, t_rot in (
            ("left", left_pos, left_rot),
            ("right", right_pos, right_rot),
        ):
            if t_pos is None and t_rot is None:
                continue
            sid = self.ee_site_ids[side]
            mujoco.mj_jacSite(self.model, self._ik_data, self._jacp, self._jacr, sid)

            if t_pos is not None:
                cur_pos = self._ik_data.site_xpos[sid]
                e_pos = np.asarray(t_pos, dtype=np.float64) - cur_pos
                j_rows.append(self._jacp[:, active_dof].copy())
                e_rows.append(e_pos)
                w_rows.append(np.full(3, pos_weight, dtype=np.float64))

            if t_rot is not None:
                cur_rot = self._ik_data.site_xmat[sid].reshape(3, 3)
                e_rot = self._compute_rot_error_world(
                    cur_rot, np.asarray(t_rot, dtype=np.float64)
                )
                j_rows.append(self._jacr[:, active_dof].copy())
                e_rows.append(e_rot)
                w_rows.append(np.full(3, rot_weight, dtype=np.float64))

        J = np.vstack(j_rows)
        e = np.concatenate(e_rows)
        w = np.concatenate(w_rows)

        # Damped least squares: (J^T W J + lambda^2 I) dq_task = J^T W e
        JtW = J.T * w[np.newaxis, :]
        A = JtW @ J + (damping * damping) * np.eye(n_dof, dtype=np.float64)
        J_pinv = np.linalg.solve(A, JtW)
        dq_task = J_pinv @ e

        # Project posture regularization into the task nullspace so it never biases EE accuracy
        if posture_weight > 0.0:
            null_proj = np.eye(n_dof, dtype=np.float64) - J_pinv @ J
            dq_posture = posture_weight * (null_proj @ (q_nom - q_target))
            dq = dq_task + dq_posture
        else:
            dq = dq_task

        dq = np.clip(dq, -max_dq, max_dq)
        q_next = np.clip(q_target + 0.25 * dq, active_low, active_high)

        # Write back to internal buffers
        for name, sl in slices:
            if name == "torso":
                self._q_target_torso = q_next[sl].copy()
            elif name == "left":
                self._q_target_left = q_next[sl].copy()
            elif name == "right":
                self._q_target_right = q_next[sl].copy()

        # Feedforward gravity-bias compensation for position actuators (qfrc_bias / kp)
        kp = self.model.actuator_gainprm[active_act, 0]
        grav_ff = np.where(kp > 1e-6, data.qfrc_bias[active_dof] / kp, 0.0)
        grav_ff = np.clip(grav_ff, -0.25, 0.25)
        data.ctrl[active_act] = np.clip(q_next + grav_ff, active_low, active_high)
        return dq


class ActiveGaze:
    """Active 3-DoF neck gaze controller for Dyna Taku."""

    def __init__(self, model: mujoco.MjModel, prefix: str = "taku_1/") -> None:
        self.model = model
        self.prefix = prefix

        self.torso_body_id = _resolve_id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}torso_body_link"
        )

        # Prefer head_pitch_link as the gaze origin (closest fixed pivot to head cameras),
        # falling back to head_yaw_link or torso_body_link if unavailable.
        origin_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}head_pitch_link"
        )
        if origin_id < 0:
            origin_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}head_yaw_link"
            )
        self.origin_body_id = int(origin_id) if origin_id >= 0 else self.torso_body_id

        cam_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            f"{prefix}head_camera_left_optical_center_frame",
        )
        self.camera_id = int(cam_id) if cam_id >= 0 else -1

        (
            self.head_qpos_ids,
            self.head_dof_ids,
            self.head_act_ids,
            self.head_low,
            self.head_high,
        ) = _resolve_joint_group(model, prefix, HEAD_JOINTS)

    def get_gaze_ray(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Return `(origin_world, look_dir_world)` for the head camera (unit look vector)."""
        if self.camera_id >= 0:
            origin = data.cam_xpos[self.camera_id].copy()
            # MuJoCo cameras look along local -Z.
            look_dir = -data.cam_xmat[self.camera_id].reshape(3, 3)[:, 2].copy()
        else:
            origin = data.xpos[self.origin_body_id].copy()
            look_dir = data.xmat[self.origin_body_id].reshape(3, 3)[:, 0].copy()
        norm = float(np.linalg.norm(look_dir))
        if norm > 1e-12:
            look_dir = look_dir / norm
        return origin, look_dir

    def look_at(
        self,
        data: mujoco.MjData,
        target_world: np.ndarray,
        gain: float = 1.0,
    ) -> tuple[float, float]:
        """Point the 3-DoF head toward `target_world` and write to head `data.ctrl`.

        Sign conventions verified against Dyna Taku MuJoCo kinematics:
        - In `torso_body_link` frame, +X is forward, +Y is left, +Z is up.
        - `head_yaw_joint` (axis +Z, [-1.046, 1.046]): positive turns left (+Y).
        - `head_pitch_joint` (axis +Y, [0.0, 0.523]): positive pitches head DOWN (-Z).
        - `head_roll_joint` is held at 0.0.

        Returns `(cmd_yaw, cmd_pitch)` in radians.
        """
        target = np.asarray(target_world, dtype=np.float64)
        origin = data.xpos[self.origin_body_id]
        r_torso = data.xmat[self.torso_body_id].reshape(3, 3)

        vec_local = r_torso.T @ (target - origin)
        vx, vy, vz = float(vec_local[0]), float(vec_local[1]), float(vec_local[2])

        desired_yaw = math.atan2(vy, vx)
        horiz = math.hypot(vx, vy)
        desired_pitch = math.atan2(-vz, horiz)

        desired_yaw = float(np.clip(desired_yaw, self.head_low[0], self.head_high[0]))
        desired_pitch = float(
            np.clip(desired_pitch, self.head_low[1], self.head_high[1])
        )

        alpha = float(np.clip(gain, 0.0, 1.0))
        if alpha >= 1.0:
            cmd_yaw = desired_yaw
            cmd_pitch = desired_pitch
        else:
            cur_yaw = float(data.ctrl[self.head_act_ids[0]])
            cur_pitch = float(data.ctrl[self.head_act_ids[1]])
            cmd_yaw = float(
                np.clip(
                    cur_yaw + alpha * (desired_yaw - cur_yaw),
                    self.head_low[0],
                    self.head_high[0],
                )
            )
            cmd_pitch = float(
                np.clip(
                    cur_pitch + alpha * (desired_pitch - cur_pitch),
                    self.head_low[1],
                    self.head_high[1],
                )
            )

        data.ctrl[self.head_act_ids[0]] = cmd_yaw
        data.ctrl[self.head_act_ids[1]] = cmd_pitch
        data.ctrl[self.head_act_ids[2]] = 0.0
        return cmd_yaw, cmd_pitch
