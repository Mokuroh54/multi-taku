"""Holonomic 4-wheel swerve drive controller for Dyna Taku in MuJoCo."""

from __future__ import annotations

import math

import mujoco
import numpy as np

_WHEEL_MODULES: tuple[str, ...] = (
    "right_front",
    "right_back",
    "left_front",
    "left_back",
)


def _wrap_angle(angle: float) -> float:
    """Wrap an angle in radians to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class SwerveDrive:
    """4-wheel independent steering + drive controller for a Dyna Taku base."""

    def __init__(
        self,
        model: mujoco.MjModel,
        prefix: str = "taku_1/",
        wheel_radius: float = 0.0625,
    ) -> None:
        if wheel_radius <= 0.0:
            raise ValueError(f"wheel_radius must be positive, got {wheel_radius}")

        self.model = model
        self.prefix = prefix
        self.wheel_radius = float(wheel_radius)

        base_name = f"{prefix}agv_base_link"
        self.base_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, base_name
        )
        if self.base_body_id < 0:
            raise ValueError(f"Base body not found in model: {base_name!r}")

        # Compute wheel steering-axis offsets in agv_base_link frame at qpos0
        tmp_data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, tmp_data)
        base_pos = tmp_data.xpos[self.base_body_id]
        base_mat = tmp_data.xmat[self.base_body_id].reshape(3, 3)

        steer_qpos_adrs: list[int] = []
        steer_act_ids: list[int] = []
        wheel_act_ids: list[int] = []
        wheel_max_speeds: list[float] = []
        wheel_positions: list[tuple[float, float]] = []

        for module in _WHEEL_MODULES:
            steer_name = f"{prefix}agv_{module}_steering_joint"
            wheel_name = f"{prefix}agv_{module}_rotate_joint"

            steer_jid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, steer_name
            )
            if steer_jid < 0:
                raise ValueError(f"Steering joint not found in model: {steer_name!r}")

            steer_aid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_ACTUATOR, steer_name
            )
            if steer_aid < 0:
                raise ValueError(
                    f"Steering actuator not found in model: {steer_name!r}"
                )

            wheel_aid = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_ACTUATOR, wheel_name
            )
            if wheel_aid < 0:
                raise ValueError(f"Wheel actuator not found in model: {wheel_name!r}")

            rel = base_mat.T @ (tmp_data.xanchor[steer_jid] - base_pos)
            wheel_positions.append((float(rel[0]), float(rel[1])))
            steer_qpos_adrs.append(int(model.jnt_qposadr[steer_jid]))
            steer_act_ids.append(int(steer_aid))
            wheel_act_ids.append(int(wheel_aid))

            if model.actuator_ctrllimited[wheel_aid]:
                lo, hi = model.actuator_ctrlrange[wheel_aid]
                wheel_max_speeds.append(float(min(abs(lo), abs(hi))))
            else:
                wheel_max_speeds.append(math.inf)

        self.steer_qpos_adrs: tuple[int, ...] = tuple(steer_qpos_adrs)
        self.steer_act_ids: tuple[int, ...] = tuple(steer_act_ids)
        self.wheel_act_ids: tuple[int, ...] = tuple(wheel_act_ids)
        self.wheel_max_speeds: tuple[float, ...] = tuple(wheel_max_speeds)
        self.wheel_positions: np.ndarray = np.asarray(
            wheel_positions, dtype=np.float64
        )

    def get_pose(self, data: mujoco.MjData) -> tuple[float, float, float]:
        """Return world-frame (x, y, yaw) of agv_base_link."""
        pos = data.xpos[self.base_body_id]
        mat = data.xmat[self.base_body_id].reshape(3, 3)
        yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
        return float(pos[0]), float(pos[1]), yaw

    def set_velocity(
        self,
        data: mujoco.MjData,
        vx: float,
        vy: float,
        omega: float,
        deadband: float = 1e-3,
    ) -> None:
        """Command body-frame chassis velocity (vx, vy, omega) in m/s and rad/s."""
        target_steers: list[float] = []
        target_wheels: list[float] = []
        desat_scale = 1.0

        for i in range(4):
            wx, wy = float(self.wheel_positions[i, 0]), float(self.wheel_positions[i, 1])
            v_wx = vx - omega * wy
            v_wy = vy + omega * wx
            speed = math.hypot(v_wx, v_wy)
            q_steer = float(data.qpos[self.steer_qpos_adrs[i]])

            if speed < deadband:
                target_steers.append(q_steer)
                target_wheels.append(0.0)
                continue

            theta = math.atan2(v_wy, v_wx)
            wheel_vel = speed / self.wheel_radius

            # Shortest-angle steering with wheel-direction flipping (|angle_err| <= pi/2)
            err_fwd = _wrap_angle(theta - q_steer)
            err_rev = _wrap_angle(theta + math.pi - q_steer)
            if abs(err_rev) < abs(err_fwd):
                angle_err = err_rev
                wheel_vel = -wheel_vel
            else:
                angle_err = err_fwd

            target_steer = q_steer + angle_err

            # Attenuate drive velocity when steering is misaligned to reduce scrub
            wheel_vel *= math.cos(angle_err)

            max_w = self.wheel_max_speeds[i]
            if abs(wheel_vel) > max_w and max_w > 0.0:
                desat_scale = min(desat_scale, max_w / abs(wheel_vel))

            target_steers.append(target_steer)
            target_wheels.append(wheel_vel)

        for i in range(4):
            data.ctrl[self.steer_act_ids[i]] = target_steers[i]
            data.ctrl[self.wheel_act_ids[i]] = target_wheels[i] * desat_scale

    def track_pose(
        self,
        data: mujoco.MjData,
        target_x: float,
        target_y: float,
        target_yaw: float,
        kp_xy: float = 1.6,
        kp_yaw: float = 2.0,
        max_v: float = 0.65,
        max_omega: float = 1.2,
    ) -> tuple[float, float]:
        """Drive base toward world pose (target_x, target_y, target_yaw).

        Returns (position_error_m, abs_yaw_error_rad).
        """
        x, y, yaw = self.get_pose(data)
        dx = target_x - x
        dy = target_y - y
        dyaw = _wrap_angle(target_yaw - yaw)
        pos_err = math.hypot(dx, dy)

        c = math.cos(yaw)
        s = math.sin(yaw)
        ex_body = c * dx + s * dy
        ey_body = -s * dx + c * dy

        vx = kp_xy * ex_body
        vy = kp_xy * ey_body
        v_norm = math.hypot(vx, vy)
        if v_norm > max_v and v_norm > 0.0:
            scale = max_v / v_norm
            vx *= scale
            vy *= scale

        omega = max(-max_omega, min(max_omega, kp_yaw * dyaw))
        self.set_velocity(data, vx, vy, omega)
        return pos_err, abs(dyaw)
