"""Synchronized Dual-Taku Laundry Relay finite-state machine."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from multi_taku.controller import TakuController

# Offset from ee_fk_target_frame to midpoint of DynaClaw fingertips along -Z_ee
PINCH_OFFSET_Z = 0.159

GRIP_OPEN = 0.034
GRIP_CLOSE = -0.0055


def _min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def _lerp(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    return (1.0 - alpha) * a + alpha * b


def _topdown_rot(yaw: float) -> np.ndarray:
    """Top-down DynaClaw orientation matching Taku's home wrist alignment.

    Columns are [X_ee (finger closing axis, robot right), Y_ee (robot forward), Z_ee (world up)].
    """
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [s, c, 0.0],
            [-c, s, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _body_to_world(base_pose: tuple[float, float, float], local_xyz: np.ndarray) -> np.ndarray:
    bx, by, byaw = base_pose
    c, s = math.cos(byaw), math.sin(byaw)
    return np.array(
        [
            bx + c * local_xyz[0] - s * local_xyz[1],
            by + s * local_xyz[0] + c * local_xyz[1],
            local_xyz[2],
        ],
        dtype=np.float64,
    )


def _handle_rot_for_robot(basket_xmat: np.ndarray, robot_yaw: float) -> np.ndarray:
    """Align Y_ee with the basket's +/-X rail axis closest to the robot's forward direction."""
    bx_axis = basket_xmat[:, 0].copy()
    bx_axis[2] = 0.0
    norm = float(np.linalg.norm(bx_axis))
    if norm < 1e-6:
        return _topdown_rot(robot_yaw)
    bx_axis /= norm
    robot_fwd = np.array([math.cos(robot_yaw), math.sin(robot_yaw), 0.0])
    y_ee = bx_axis if float(np.dot(bx_axis, robot_fwd)) >= 0.0 else -bx_axis
    z_ee = np.array([0.0, 0.0, 1.0])
    x_ee = np.cross(y_ee, z_ee)
    return np.column_stack([x_ee, y_ee, z_ee])


@dataclass
class RelayStatus:
    phase: str
    phase_time: float
    total_time: float
    basket_pos: np.ndarray
    done: bool


class LaundryRelayCoordinator:
    """Coordinates Taku 1 and Taku 2 through a physical bimanual laundry basket relay.

    Sequence:
      1. T1_PREGRASP       : Taku 1 opens grippers & positions hands above washer basket handles;
                             Taku 2 swerves toward the center handoff zone.
      2. T1_DESCEND        : Taku 1 lowers DynaClaws onto the raised front handles.
      3. T1_CLOSE          : Taku 1 clamps onto the handles.
      4. T1_LIFT           : Taku 1 lifts the basket cleanly off the washer and pulls to carry pose.
      5. SWERVE_TO_HANDOFF : Taku 1 swerves & rotates 180 deg to center facing Taku 2 while carrying;
                             Taku 2 finishes positioning at center facing Taku 1.
      6. T2_PREGRASP       : Taku 1 holds basket steady; Taku 2 positions open grippers above far handles.
      7. T2_DESCEND        : Taku 2 descends straight onto the far handles.
      8. DUAL_GRASP        : Taku 2 closes grippers — real 0.5s dual-robot physical load transfer.
      9. T1_RELEASE        : Taku 1 opens grippers & lifts arms clear; Taku 2 holds the basket.
     10. SWERVE_TO_DRYER   : Taku 2 swerves & rotates 180 deg to face the dryer while carrying;
                             Taku 1 swerves back toward the washer and watches.
     11. T2_PLACE          : Taku 2 lowers the basket smoothly onto the dryer counter.
     12. T2_RELEASE        : Taku 2 opens grippers & retracts arms to ready pose.
     13. DONE              : Clean hero hold with mutual gaze.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        taku1: TakuController,
        taku2: TakuController,
        control_decimation: int = 5,
    ) -> None:
        self.model = model
        self.data = data
        self.t1 = taku1
        self.t2 = taku2
        self.control_decimation = control_decimation
        self._step_count = 0

        self._basket_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "laundry_basket")
        self._handle_gids = {
            name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("handle_t1_left", "handle_t1_right", "handle_t2_left", "handle_t2_right")
        }

        self.phase = "T1_PREGRASP"
        self.phase_start_t = float(data.time)
        self._phase_entered = False

        # Snapshot buffers for smooth phase-local interpolation
        self._t1_l_start = np.zeros(3)
        self._t1_r_start = np.zeros(3)
        self._t2_l_start = np.zeros(3)
        self._t2_r_start = np.zeros(3)
        self._t2_grasp_l = np.zeros(3)
        self._t2_grasp_r = np.zeros(3)
        self._t2_grasp_rot = np.eye(3)
        self._t1_arm_start_l = np.zeros(7)
        self._t1_arm_start_r = np.zeros(7)
        self._t2_arm_start_l = np.zeros(7)
        self._t2_arm_start_r = np.zeros(7)

        # Carry pose in robot body frame (EE target frame, so pinch is 0.159m lower)
        # T1 holds inner handles (y = +/-0.125); T2 holds outer handles (y = +/-0.225)
        self._carry_left_local = np.array([0.42, 0.12, 1.06])
        self._carry_right_local = np.array([0.42, -0.12, 1.06])
        self._ready_left_local = np.array([0.05, 0.34, 1.04])
        self._ready_right_local = np.array([0.05, -0.34, 1.04])

    @property
    def basket_pos(self) -> np.ndarray:
        return self.data.xpos[self._basket_bid].copy()

    def _handle_pos(self, name: str) -> np.ndarray:
        return self.data.geom_xpos[self._handle_gids[name]].copy()

    def _basket_xmat(self) -> np.ndarray:
        return self.data.xmat[self._basket_bid].reshape(3, 3).copy()

    def _transition(self, next_phase: str) -> None:
        self.phase = next_phase
        self.phase_start_t = float(self.data.time)
        self._phase_entered = False

    def _snapshot_ees(self) -> None:
        self._t1_l_start = self.t1.ee_pose("left")[0]
        self._t1_r_start = self.t1.ee_pose("right")[0]
        self._t2_l_start = self.t2.ee_pose("left")[0]
        self._t2_r_start = self.t2.ee_pose("right")[0]

    def _snapshot_arm_joints(self) -> None:
        self._t1_arm_start_l = self.data.qpos[self.t1.ik.left_qpos_ids].copy()
        self._t1_arm_start_r = self.data.qpos[self.t1.ik.right_qpos_ids].copy()
        self._t2_arm_start_l = self.data.qpos[self.t2.ik.left_qpos_ids].copy()
        self._t2_arm_start_r = self.data.qpos[self.t2.ik.right_qpos_ids].copy()

    def _command_arm_joints(
        self, ctrl: TakuController, q_left: np.ndarray, q_right: np.ndarray
    ) -> None:
        """Directly command left/right 7-DoF arm actuators with gravity feedforward."""
        ik = ctrl.ik
        for q_des, act_ids, dof_ids, lo, hi in (
            (q_left, ik.left_act_ids, ik.left_dof_ids, ik.left_low, ik.left_high),
            (q_right, ik.right_act_ids, ik.right_dof_ids, ik.right_low, ik.right_high),
        ):
            kp = self.model.actuator_gainprm[act_ids, 0]
            ff = np.where(kp > 1e-6, self.data.qfrc_bias[dof_ids] / np.maximum(kp, 1e-6), 0.0)
            self.data.ctrl[act_ids] = np.clip(q_des + ff, lo, hi)

    def _hold_carry(self, ctrl: TakuController, z_ee: float = 1.15, x_fwd: float = 0.35) -> None:
        pose = ctrl.base_pose
        rot = _topdown_rot(pose[2])
        l_pos = _body_to_world(pose, np.array([x_fwd, 0.15, z_ee]))
        r_pos = _body_to_world(pose, np.array([x_fwd, -0.15, z_ee]))
        ctrl.reach_ee(
            left_pos=l_pos,
            left_rot=rot,
            right_pos=r_pos,
            right_rot=rot,
            use_torso=False,
            rot_weight=0.55,
        )

    def _hold_ready(self, ctrl: TakuController) -> None:
        pose = ctrl.base_pose
        rot = _topdown_rot(pose[2])
        l_pos = _body_to_world(pose, self._ready_left_local)
        r_pos = _body_to_world(pose, self._ready_right_local)
        ctrl.reach_ee(
            left_pos=l_pos,
            left_rot=rot,
            right_pos=r_pos,
            right_rot=rot,
            use_torso=False,
            rot_weight=0.35,
        )

    def step(self) -> RelayStatus:
        """Update control commands (decimated) and return current relay status."""
        self._step_count += 1
        if (self._step_count - 1) % self.control_decimation == 0:
            self._update_control()
        return RelayStatus(
            phase=self.phase,
            phase_time=float(self.data.time) - self.phase_start_t,
            total_time=float(self.data.time),
            basket_pos=self.basket_pos,
            done=self.phase == "DONE",
        )

    def _update_control(self) -> None:
        t = float(self.data.time)
        pt = t - self.phase_start_t
        bpos = self.basket_pos

        # Smoothly blend folding torso from home (-0.15, 0.60, -0.45) to gentle forward stance
        a_torso = _min_jerk(t / 1.2)
        f_low = -0.15 + a_torso * (-0.06 - (-0.15))
        f_high = 0.60 + a_torso * (0.54 - 0.60)
        w_pitch = -0.45 + a_torso * (-0.48 - (-0.45))
        self.t1.set_torso(f_low, f_high, w_pitch, 0.0)
        self.t2.set_torso(f_low, f_high, w_pitch, 0.0)

        if self.phase == "T1_PREGRASP":
            if not self._phase_entered:
                self._snapshot_ees()
                self._phase_entered = True
            dur = 1.5
            # Lift Z first so arms clear the basket rim before reaching forward
            alpha_z = _min_jerk(pt / (0.55 * dur))
            alpha_xy = _min_jerk((pt - 0.30 * dur) / (0.70 * dur))
            self.t1.track_base(-1.11, 0.0, math.pi)
            self.t1.set_grippers(GRIP_OPEN, GRIP_OPEN)

            hl = self._handle_pos("handle_t1_left") + np.array([0.0, 0.0, PINCH_OFFSET_Z + 0.11])
            hr = self._handle_pos("handle_t1_right") + np.array([0.0, 0.0, PINCH_OFFSET_Z + 0.11])
            l_cmd = _lerp(self._t1_l_start, hl, alpha_xy)
            r_cmd = _lerp(self._t1_r_start, hr, alpha_xy)
            l_cmd[2] = (1.0 - alpha_z) * self._t1_l_start[2] + alpha_z * hl[2]
            r_cmd[2] = (1.0 - alpha_z) * self._t1_r_start[2] + alpha_z * hr[2]
            rot1 = _handle_rot_for_robot(self._basket_xmat(), self.t1.base_pose[2])
            self.t1.reach_ee(
                left_pos=l_cmd,
                left_rot=rot1,
                right_pos=r_cmd,
                right_rot=rot1,
                rot_weight=0.55,
            )
            self.t1.look_at(bpos + np.array([0.0, 0.0, 0.12]))

            # Taku 2 glides smoothly toward staging stance in parallel (arms stay in clean home pose)
            self.t2.track_base(0.72, 0.0, math.pi, max_v=0.45, max_omega=1.2)
            self.t2.set_grippers(GRIP_OPEN, GRIP_OPEN)
            self.t2.look_at(self.t1.head_pos)

            if pt >= dur:
                self._transition("T1_DESCEND")

        elif self.phase == "T1_DESCEND":
            if not self._phase_entered:
                self._snapshot_ees()
                self._phase_entered = True
            dur = 1.0
            alpha = _min_jerk(pt / dur)
            self.t1.track_base(-1.11, 0.0, math.pi)
            self.t1.set_grippers(GRIP_OPEN, GRIP_OPEN)

            hl = self._handle_pos("handle_t1_left") + np.array([0.0, 0.0, PINCH_OFFSET_Z - 0.015])
            hr = self._handle_pos("handle_t1_right") + np.array([0.0, 0.0, PINCH_OFFSET_Z - 0.015])
            rot1 = _handle_rot_for_robot(self._basket_xmat(), self.t1.base_pose[2])
            self.t1.reach_ee(
                left_pos=_lerp(self._t1_l_start, hl, alpha),
                left_rot=rot1,
                right_pos=_lerp(self._t1_r_start, hr, alpha),
                right_rot=rot1,
                rot_weight=0.6,
            )
            self.t1.look_at(bpos + np.array([0.0, 0.0, 0.12]))

            self.t2.track_base(0.72, 0.0, math.pi, max_v=0.45, max_omega=1.2)
            self.t2.set_grippers(GRIP_OPEN, GRIP_OPEN)
            self.t2.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            if pt >= dur:
                self._transition("T1_CLOSE")

        elif self.phase == "T1_CLOSE":
            if not self._phase_entered:
                self._phase_entered = True
            dur = 0.45
            self.t1.track_base(-1.11, 0.0, math.pi)
            self.t1.set_grippers(GRIP_CLOSE, GRIP_CLOSE)
            hl = self._handle_pos("handle_t1_left") + np.array([0.0, 0.0, PINCH_OFFSET_Z - 0.015])
            hr = self._handle_pos("handle_t1_right") + np.array([0.0, 0.0, PINCH_OFFSET_Z - 0.015])
            rot1 = _handle_rot_for_robot(self._basket_xmat(), self.t1.base_pose[2])
            self.t1.reach_ee(left_pos=hl, left_rot=rot1, right_pos=hr, right_rot=rot1, rot_weight=0.6)
            self.t1.look_at(bpos + np.array([0.0, 0.0, 0.12]))

            self.t2.track_base(0.72, 0.0, math.pi, max_v=0.45, max_omega=1.2)
            self.t2.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            if pt >= dur:
                self._transition("T1_LIFT")

        elif self.phase == "T1_LIFT":
            if not self._phase_entered:
                self._snapshot_ees()
                self._phase_entered = True
            dur = 1.1
            alpha = _min_jerk(pt / dur)
            self.t1.track_base(-1.11, 0.0, math.pi)
            self.t1.set_grippers(GRIP_CLOSE, GRIP_CLOSE)

            pose1 = self.t1.base_pose
            l_tgt = _body_to_world(pose1, self._carry_left_local)
            r_tgt = _body_to_world(pose1, self._carry_right_local)
            rot1 = _topdown_rot(pose1[2])
            self.t1.reach_ee(
                left_pos=_lerp(self._t1_l_start, l_tgt, alpha),
                left_rot=rot1,
                right_pos=_lerp(self._t1_r_start, r_tgt, alpha),
                right_rot=rot1,
                rot_weight=0.55,
            )
            self.t1.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            self.t2.track_base(0.72, 0.0, math.pi, max_v=0.45, max_omega=1.2)
            self.t2.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            if pt >= dur:
                self._transition("SWERVE_TO_HANDOFF")

        elif self.phase == "SWERVE_TO_HANDOFF":
            if not self._phase_entered:
                self._phase_entered = True
            dur = 4.6
            # Smooth holonomic translation + monotonic 180 deg turn (finishes at 3.3s, settles cleanly to 0.00 rad)
            a_turn = _min_jerk(pt / 3.3)
            yaw1_ref = math.pi * (1.0 - a_turn)
            x1_ref = -1.10 + a_turn * (-0.43 - (-1.10))
            pos_err1, yaw_err1 = self.t1.track_base(
                x1_ref, 0.0, yaw1_ref, kp_xy=1.8, kp_yaw=2.4, max_v=0.45, max_omega=1.35
            )
            self.t1.set_grippers(GRIP_CLOSE, GRIP_CLOSE)
            self.t1.look_at(self.t2.head_pos)

            pos_err2, yaw_err2 = self.t2.track_base(
                0.76, 0.0, math.pi, kp_xy=1.6, kp_yaw=2.0, max_v=0.45, max_omega=1.4
            )
            self.t2.set_grippers(GRIP_OPEN, GRIP_OPEN)
            self.t2.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            if (pos_err1 < 0.025 and yaw_err1 < 0.03 and pos_err2 < 0.025 and yaw_err2 < 0.03 and pt >= 3.8) or pt >= dur:
                self.t1.reset_ik(sync_from_data=True)
                self._transition("T2_APPROACH")

        elif self.phase == "T2_APPROACH":
            if not self._phase_entered:
                self._phase_entered = True
            dur = 1.6
            # Taku 1 holds basket steady; Taku 2 glides cleanly to +0.41 with arms in neutral home pose
            self.t1.track_base(-0.43, 0.0, 0.0, max_v=0.18, max_omega=0.4)
            self.t1.set_grippers(GRIP_CLOSE, GRIP_CLOSE)
            self.t1.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            pos_err2, yaw_err2 = self.t2.track_base(
                0.41, 0.0, math.pi, kp_xy=2.2, kp_yaw=2.0, max_v=0.50, max_omega=0.8
            )
            self.t2.set_grippers(GRIP_OPEN, GRIP_OPEN)
            self.t2.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            if (pos_err2 < 0.02 and yaw_err2 < 0.03 and pt >= 0.6) or pt >= dur:
                self.t2.reset_ik(sync_from_data=True)
                self._transition("T2_PREGRASP")

        elif self.phase == "T2_PREGRASP":
            if not self._phase_entered:
                self._snapshot_ees()
                self._phase_entered = True
            dur = 1.5
            # Lift Z first from home, then smoothly extend XY above outer handles
            alpha_z = _min_jerk(pt / (0.55 * dur))
            alpha_xy = _min_jerk((pt - 0.30 * dur) / (0.70 * dur))

            # Taku 1 holds basket steady in joint space at the handoff zone
            self.t1.track_base(-0.43, 0.0, 0.0, max_v=0.15, max_omega=0.4)
            self.t1.set_grippers(GRIP_CLOSE, GRIP_CLOSE)
            self.t1.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            # Taku 2 is now stationary at +0.41 and reaches cleanly 8cm above the outer handles
            self.t2.track_base(0.41, 0.0, math.pi, max_v=0.15, max_omega=0.4)
            self.t2.set_grippers(GRIP_OPEN, GRIP_OPEN)
            hl2 = self._handle_pos("handle_t2_left") + np.array([0.0, 0.0, PINCH_OFFSET_Z + 0.08])
            hr2 = self._handle_pos("handle_t2_right") + np.array([0.0, 0.0, PINCH_OFFSET_Z + 0.08])
            l2_cmd = _lerp(self._t2_l_start, hl2, alpha_xy)
            r2_cmd = _lerp(self._t2_r_start, hr2, alpha_xy)
            l2_cmd[2] = (1.0 - alpha_z) * self._t2_l_start[2] + alpha_z * hl2[2]
            r2_cmd[2] = (1.0 - alpha_z) * self._t2_r_start[2] + alpha_z * hr2[2]
            rot2 = _handle_rot_for_robot(self._basket_xmat(), self.t2.base_pose[2])
            self.t2.reach_ee(
                left_pos=l2_cmd,
                left_rot=rot2,
                right_pos=r2_cmd,
                right_rot=rot2,
                rot_weight=0.35,
            )
            self.t2.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            if pt >= dur:
                self._transition("T2_DESCEND")

        elif self.phase == "T2_DESCEND":
            if not self._phase_entered:
                self._snapshot_ees()
                self._t2_grasp_l = self._handle_pos("handle_t2_left") + np.array([0.0, 0.0, PINCH_OFFSET_Z - 0.015])
                self._t2_grasp_r = self._handle_pos("handle_t2_right") + np.array([0.0, 0.0, PINCH_OFFSET_Z - 0.015])
                self._t2_grasp_rot = _handle_rot_for_robot(self._basket_xmat(), self.t2.base_pose[2])
                self._phase_entered = True
            dur = 1.1
            alpha = _min_jerk(pt / dur)

            self.t1.track_base(-0.43, 0.0, 0.0, max_v=0.15, max_omega=0.4)
            self.t1.set_grippers(GRIP_CLOSE, GRIP_CLOSE)
            self.t1.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            self.t2.track_base(0.41, 0.0, math.pi, max_v=0.15, max_omega=0.4)
            self.t2.set_grippers(GRIP_OPEN, GRIP_OPEN)
            self.t2.reach_ee(
                left_pos=_lerp(self._t2_l_start, self._t2_grasp_l, alpha),
                left_rot=self._t2_grasp_rot,
                right_pos=_lerp(self._t2_r_start, self._t2_grasp_r, alpha),
                right_rot=self._t2_grasp_rot,
                rot_weight=0.35,
            )
            self.t2.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            if pt >= dur:
                self._transition("DUAL_GRASP")

        elif self.phase == "DUAL_GRASP":
            if not self._phase_entered:
                self._phase_entered = True
            dur = 0.55

            # Both robots hold the basket simultaneously — real physical load transfer
            self.t1.track_base(-0.43, 0.0, 0.0, max_v=0.12, max_omega=0.3)
            self.t1.set_grippers(GRIP_CLOSE, GRIP_CLOSE)
            self.t1.look_at(self.t2.head_pos)

            self.t2.track_base(0.41, 0.0, math.pi, max_v=0.12, max_omega=0.3)
            self.t2.set_grippers(GRIP_CLOSE, GRIP_CLOSE)
            self.t2.reach_ee(
                left_pos=self._t2_grasp_l,
                left_rot=self._t2_grasp_rot,
                right_pos=self._t2_grasp_r,
                right_rot=self._t2_grasp_rot,
                rot_weight=0.35,
            )
            self.t2.look_at(self.t1.head_pos)

            if pt >= dur:
                self.t1.reset_ik(sync_from_data=True)
                self._transition("T1_RELEASE")

        elif self.phase == "T1_RELEASE":
            if not self._phase_entered:
                self._snapshot_ees()
                self._phase_entered = True
            dur = 1.0
            # Open grippers, lift straight up +16cm first, then pull back -14cm (narrow, zero T2 wrist bump)
            alpha_z = _min_jerk(pt / (0.55 * dur))
            alpha_x = _min_jerk((pt - 0.35 * dur) / (0.65 * dur))

            self.t1.track_base(-0.43, 0.0, 0.0, max_v=0.15, max_omega=0.3)
            self.t1.set_grippers(GRIP_OPEN, GRIP_OPEN)
            rot1 = _topdown_rot(self.t1.base_pose[2])
            self.t1.reach_ee(
                left_pos=self._t1_l_start + np.array([-0.14 * alpha_x, 0.0, 0.16 * alpha_z]),
                left_rot=rot1,
                right_pos=self._t1_r_start + np.array([-0.14 * alpha_x, 0.0, 0.16 * alpha_z]),
                right_rot=rot1,
                rot_weight=0.4,
            )
            self.t1.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            # Taku 2 holds basket steadily in joint space while Taku 1 lifts clear
            self.t2.track_base(0.41, 0.0, math.pi, max_v=0.15, max_omega=0.3)
            self.t2.set_grippers(GRIP_CLOSE, GRIP_CLOSE)
            self.t2.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            if pt >= dur:
                self._transition("SWERVE_TO_DRYER")

        elif self.phase == "SWERVE_TO_DRYER":
            if not self._phase_entered:
                self._snapshot_arm_joints()
                self._phase_entered = True
            dur = 4.6

            # Taku 1 steps straight back to -0.82 (clear of T2's spin) and waits quietly watching T2
            self.t1.track_base(-0.82, 0.0, 0.0, kp_xy=1.5, kp_yaw=1.6, max_v=0.45, max_omega=0.9)
            self.t1.set_grippers(GRIP_OPEN, GRIP_OPEN)
            a_park = _min_jerk((pt - 0.5) / 1.0)
            q_park = np.array([0.0, 0.0, 0.0, -0.35, 0.0, 0.0, 0.0])
            self._command_arm_joints(
                self.t1,
                _lerp(self._t1_arm_start_l, q_park, a_park),
                _lerp(self._t1_arm_start_r, q_park, a_park),
            )
            self.t1.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            # Taku 2 swerves holonomically + monotonic 180 deg turn to face the dryer (rigid carry cradle)
            a_turn = _min_jerk(pt / 3.4)
            yaw2_ref = math.pi * (1.0 - a_turn)
            x2_ref = 0.41 + a_turn * (1.12 - 0.41)
            pos_err2, yaw_err2 = self.t2.track_base(
                x2_ref, 0.0, yaw2_ref, kp_xy=1.8, kp_yaw=2.4, max_v=0.45, max_omega=1.35
            )
            self.t2.set_grippers(GRIP_CLOSE, GRIP_CLOSE)
            self.t2.look_at(np.array([1.60, 0.0, 0.85]))

            if (pos_err2 < 0.025 and yaw_err2 < 0.03 and pt >= 3.9) or pt >= dur:
                self.t2.reset_ik(sync_from_data=True)
                self._transition("T2_PLACE")

        elif self.phase == "T2_PLACE":
            if not self._phase_entered:
                self._snapshot_ees()
                self._phase_entered = True
            dur = 1.4
            alpha = _min_jerk(pt / dur)

            # Taku 1 waits calmly at -0.82 watching Taku 2 place the basket
            self.t1.track_base(-0.82, 0.0, 0.0, max_v=0.20, max_omega=0.5)
            self.t1.look_at(bpos + np.array([0.0, 0.0, 0.15]))

            # Move X over the center of the dryer first (leaning folding torso forward), then gently lower Z
            alpha_xy = _min_jerk(pt / (0.60 * dur))
            alpha_z = _min_jerk((pt - 0.40 * dur) / (0.60 * dur))
            # Smooth folding-torso lean shifts shoulders +20 cm forward to reach dryer center (x = 1.72)
            self.t2.set_torso(
                -0.06 + alpha_xy * (0.28 - (-0.06)),
                0.54 + alpha_xy * (0.20 - 0.54),
                -0.48,
                0.0,
            )
            self.t2.track_base(1.11, 0.0, 0.0, max_v=0.25, max_omega=0.6)
            self.t2.set_grippers(GRIP_CLOSE, GRIP_CLOSE)
            pose2 = self.t2.base_pose
            rot2 = _topdown_rot(pose2[2])
            l_place = np.array([1.82, 0.28, 0.66 + 0.170 + PINCH_OFFSET_Z - 0.075])
            r_place = np.array([1.82, -0.28, 0.66 + 0.170 + PINCH_OFFSET_Z - 0.075])
            l_cmd = _lerp(self._t2_l_start, l_place, alpha_xy)
            r_cmd = _lerp(self._t2_r_start, r_place, alpha_xy)
            l_cmd[2] = (1.0 - alpha_z) * self._t2_l_start[2] + alpha_z * l_place[2]
            r_cmd[2] = (1.0 - alpha_z) * self._t2_r_start[2] + alpha_z * r_place[2]
            self.t2.reach_ee(
                left_pos=l_cmd,
                left_rot=rot2,
                right_pos=r_cmd,
                right_rot=rot2,
                rot_weight=0.5,
            )
            self.t2.look_at(np.array([1.72, 0.0, 0.78]))

            if pt >= dur:
                self._transition("T2_RELEASE")

        elif self.phase == "T2_RELEASE":
            if not self._phase_entered:
                self._snapshot_ees()
                self._phase_entered = True
            dur = 1.1

            # Taku 1 stays waiting at -0.82 watching Taku 2
            self.t1.track_base(-0.82, 0.0, 0.0, max_v=0.20, max_omega=0.5)
            self.t1.look_at(self.t2.head_pos)

            # Hold forward torso lean during vertical lift so hands don't drag the basket back
            self.t2.set_torso(0.28, 0.20, -0.48, 0.0)
            self.t2.track_base(1.11, 0.0, 0.0, max_v=0.20, max_omega=0.4)
            self.t2.set_grippers(GRIP_OPEN, GRIP_OPEN)
            alpha_lift = _min_jerk((pt - 0.25) / (dur - 0.25))
            pose2 = self.t2.base_pose
            rot2 = _topdown_rot(pose2[2])
            self.t2.reach_ee(
                left_pos=_lerp(self._t2_l_start, self._t2_l_start + np.array([0.0, 0.0, 0.16]), alpha_lift),
                left_rot=rot2,
                right_pos=_lerp(self._t2_r_start, self._t2_r_start + np.array([0.0, 0.0, 0.16]), alpha_lift),
                right_rot=rot2,
                rot_weight=0.4,
            )
            self.t2.look_at(self.t1.head_pos)

            if pt >= dur:
                self._transition("T2_TURN_BACK")

        elif self.phase == "T2_TURN_BACK":
            if not self._phase_entered:
                self._snapshot_arm_joints()
                self._phase_entered = True
            dur = 3.4
            # Taku 1 waits face-forward at -0.82 watching Taku 2 turn around
            self.t1.track_base(-0.82, 0.0, 0.0, max_v=0.20, max_omega=0.4)
            self.t1.look_at(self.t2.head_pos)

            # Taku 2 backs straight out clear of the dryer FIRST (0..0.95s) with arms held high,
            # THEN lowers arms and spins 180 deg to face Taku 1 cleanly!
            # Smoothly straighten T2's folding torso back to upright as it backs clear
            a_upright = _min_jerk(pt / 1.0)
            self.t2.set_torso(
                0.28 + a_upright * (-0.06 - 0.28),
                0.20 + a_upright * (0.54 - 0.20),
                -0.48,
                0.0,
            )
            a_back = _min_jerk(pt / 1.0)
            a_spin = _min_jerk((pt - 0.95) / 2.1)
            x2_ref = 1.12 + a_back * (0.58 - 1.12)
            yaw2_ref = math.pi * a_spin
            pos_err2, yaw_err2 = self.t2.track_base(
                x2_ref, 0.0, yaw2_ref, kp_xy=2.0, kp_yaw=2.6, max_v=0.55, max_omega=1.75
            )
            q_park = np.array([0.0, 0.0, 0.0, -0.35, 0.0, 0.0, 0.0])
            a_lower = _min_jerk((pt - 0.85) / 1.0)
            self._command_arm_joints(
                self.t2,
                _lerp(self._t2_arm_start_l, q_park, a_lower),
                _lerp(self._t2_arm_start_r, q_park, a_lower),
            )
            self.t2.set_grippers(GRIP_OPEN, GRIP_OPEN)
            self.t2.look_at(self.t1.head_pos)

            if (pos_err2 < 0.03 and yaw_err2 < 0.04 and pt >= 3.0) or pt >= dur:
                self._transition("CELEBRATE")

        else:  # CELEBRATE (and hold)
            if not self._phase_entered:
                self._snapshot_arm_joints()
                self._phase_entered = True
            a_raise = _min_jerk(pt / 0.75)
            wave = math.sin(2.0 * math.pi * 1.9 * max(0.0, pt - 0.45))

            # Triumphant dual-arm V-cheer + rhythmic elbow wave + DynaClaw clapping!
            q_cheer_l = np.array([-2.35, 0.48, 0.15, -0.75 + 0.38 * wave, 0.0, 0.15, 0.0])
            q_cheer_r = np.array([-2.35, -0.48, -0.15, -0.75 - 0.38 * wave, 0.0, 0.15, 0.0])
            grip_clap = 0.018 + 0.014 * math.sin(2.0 * math.pi * 1.9 * pt)

            self.t1.track_base(-0.82, 0.0, 0.0, max_v=0.15, max_omega=0.4)
            self._command_arm_joints(
                self.t1,
                _lerp(self._t1_arm_start_l, q_cheer_l, a_raise),
                _lerp(self._t1_arm_start_r, q_cheer_r, a_raise),
            )
            self.t1.set_grippers(grip_clap, grip_clap)
            self.t1.look_at(self.t2.head_pos + np.array([0.0, 0.0, 0.10 * wave]))

            self.t2.track_base(0.58, 0.0, math.pi, max_v=0.15, max_omega=0.4)
            self._command_arm_joints(
                self.t2,
                _lerp(self._t2_arm_start_l, q_cheer_l, a_raise),
                _lerp(self._t2_arm_start_r, q_cheer_r, a_raise),
            )
            self.t2.set_grippers(grip_clap, grip_clap)
            self.t2.look_at(self.t1.head_pos + np.array([0.0, 0.0, 0.10 * wave]))
