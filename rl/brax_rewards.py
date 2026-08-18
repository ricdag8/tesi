from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from mpx.rl.residual_obs_jax import projected_gravity_jax
from mpx.rl.residual_rewards_jax import quaternion_to_rpy_jax


@dataclass(frozen=True)
class PaperLikeRewardConfig:
    """Reward weights inspired by the residual-MPC paper.

    The paper uses squared norms directly. Here the penalties are normalized by
    dimension where useful, which keeps early debugging numerically calmer on
    G1 while preserving the same terms and signs.
    """

    tracking_sigma: float = 0.25
    lin_vel_tracking_weight: float = 10.0
    ang_vel_tracking_weight: float = 5.0
    action_rate_weight: float = -1.0e-3
    action_accel_weight: float = -1.0e-4
    torque_weight: float = -1.0e-4
    orientation_weight: float = 1.0
    height_weight: float = 1.0
    joint_regularization_weight: float = -1.0
    self_collision_weight: float = -1.0
    termination_weight: float = -100.0
    residual_action_weight: float = -1.0e-3
    residual_torque_weight: float = -1.0e-5
    min_base_height: float = 0.40
    max_base_height: float = 1.25
    max_roll_pitch: float = 0.9
    max_abs_velocity: float = 8.0


def compute_paper_like_reward_jax(
    qpos,
    qvel,
    command,
    tau_total,
    tau_residual,
    action,
    previous_action,
    previous_previous_action,
    q_nominal,
    *,
    control_dt: float,
    self_collision=False,
    timeout=False,
    config: PaperLikeRewardConfig = PaperLikeRewardConfig(),
):
    """Compute a residual-MPC locomotion reward close to the paper's table.

    Command layout follows the MPC convention used in this repo:
    `[vx, vy, 0, 0, 0, yaw_rate, robot_height]`.
    """

    qpos = jnp.asarray(qpos)
    qvel = jnp.asarray(qvel, dtype=qpos.dtype)
    command = jnp.asarray(command, dtype=qpos.dtype)
    tau_total = jnp.asarray(tau_total, dtype=qpos.dtype)
    tau_residual = jnp.asarray(tau_residual, dtype=qpos.dtype)
    action = jnp.asarray(action, dtype=qpos.dtype)
    previous_action = jnp.asarray(previous_action, dtype=qpos.dtype)
    previous_previous_action = jnp.asarray(previous_previous_action, dtype=qpos.dtype)
    q_nominal = jnp.asarray(q_nominal, dtype=qpos.dtype)

    base_xy_vel = qvel[..., :2]
    command_xy_vel = command[..., :2]
    command_yaw_rate = command[..., 5]
    command_height = command[..., 6]

    # Paper-style velocity tracking: exponential reward, normalized by command
    # magnitude so higher requested speeds are not excessively punished.
    lin_vel_error = base_xy_vel - command_xy_vel
    lin_vel_scale = 1.0 + jnp.linalg.norm(command_xy_vel, axis=-1)
    lin_vel_cost = jnp.sum(jnp.square(lin_vel_error), axis=-1) / jnp.square(lin_vel_scale)
    lin_vel_tracking = jnp.exp(-lin_vel_cost / config.tracking_sigma)

    yaw_rate_error = qvel[..., 5] - command_yaw_rate
    ang_vel_tracking = jnp.exp(-jnp.square(yaw_rate_error) / config.tracking_sigma)

    gravity = projected_gravity_jax(qpos[..., 3:7])
    orientation_cost = jnp.sum(jnp.square(gravity[..., :2]), axis=-1)
    orientation = jnp.exp(-orientation_cost / config.tracking_sigma)

    height_error = qpos[..., 2] - command_height
    height = jnp.exp(-jnp.square(height_error) / config.tracking_sigma)

    joint_error = qpos[..., 7:] - q_nominal
    joint_regularization = jnp.mean(jnp.square(joint_error), axis=-1)

    torque_cost = jnp.mean(jnp.square(tau_total), axis=-1)
    residual_torque_cost = jnp.mean(jnp.square(tau_residual), axis=-1)
    residual_action_cost = jnp.mean(jnp.square(action), axis=-1)

    action_rate = (action - previous_action) / control_dt
    action_accel = (action - 2.0 * previous_action + previous_previous_action) / control_dt
    action_rate_cost = jnp.mean(jnp.square(action_rate), axis=-1)
    action_accel_cost = jnp.mean(jnp.square(action_accel), axis=-1)

    rpy = quaternion_to_rpy_jax(qpos[..., 3:7])
    roll = rpy[..., 0]
    pitch = rpy[..., 1]
    finite = jnp.logical_and(jnp.all(jnp.isfinite(qpos)), jnp.all(jnp.isfinite(qvel)))
    fallen = jnp.logical_or(
        qpos[..., 2] < config.min_base_height,
        jnp.logical_or(
            qpos[..., 2] > config.max_base_height,
            jnp.logical_or(jnp.abs(roll) > config.max_roll_pitch, jnp.abs(pitch) > config.max_roll_pitch),
        ),
    )
    velocity_bad = jnp.any(jnp.abs(qvel[..., :6]) > config.max_abs_velocity)
    done = jnp.logical_or(
        timeout,
        jnp.logical_or(jnp.logical_not(finite), jnp.logical_or(fallen, velocity_bad)),
    )

    self_collision = jnp.asarray(self_collision, dtype=qpos.dtype)
    termination = done.astype(qpos.dtype)
    reward = (
        config.lin_vel_tracking_weight * lin_vel_tracking
        + config.ang_vel_tracking_weight * ang_vel_tracking
        + config.orientation_weight * orientation
        + config.height_weight * height
        + config.joint_regularization_weight * joint_regularization
        + config.torque_weight * torque_cost
        + config.residual_torque_weight * residual_torque_cost
        + config.residual_action_weight * residual_action_cost
        + config.action_rate_weight * action_rate_cost
        + config.action_accel_weight * action_accel_cost
        + config.self_collision_weight * self_collision
        + config.termination_weight * termination
    )

    metrics = {
        "reward_total": reward,
        "tracking_lin_vel": config.lin_vel_tracking_weight * lin_vel_tracking,
        "tracking_ang_vel": config.ang_vel_tracking_weight * ang_vel_tracking,
        "orientation": config.orientation_weight * orientation,
        "height": config.height_weight * height,
        "joint_regularization": config.joint_regularization_weight * joint_regularization,
        "torques": config.torque_weight * torque_cost,
        "residual_torques": config.residual_torque_weight * residual_torque_cost,
        "residual_action": config.residual_action_weight * residual_action_cost,
        "action_rate": config.action_rate_weight * action_rate_cost,
        "action_accel": config.action_accel_weight * action_accel_cost,
        "self_collision": config.self_collision_weight * self_collision,
        "termination": config.termination_weight * termination,
        "lin_vel_error": jnp.linalg.norm(lin_vel_error, axis=-1),
        "yaw_rate_error": jnp.abs(yaw_rate_error),
        "height_error": height_error,
        "roll": roll,
        "pitch": pitch,
        "base_height": qpos[..., 2],
        "timeout": jnp.asarray(timeout, dtype=qpos.dtype),
    }
    return reward.astype(jnp.float32), metrics, done
