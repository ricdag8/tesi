from __future__ import annotations

import jax.numpy as jnp


def quaternion_to_rpy_jax(quat):
    """Convert MuJoCo wxyz quaternions to roll, pitch, yaw."""

    quat = jnp.asarray(quat)
    w, x, y, z = jnp.moveaxis(quat, -1, 0)
    roll = jnp.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = 2.0 * (w * y - z * x)
    pitch = jnp.where(
        jnp.abs(sinp) >= 1.0,
        jnp.sign(sinp) * jnp.pi / 2.0,
        jnp.arcsin(sinp),
    )
    yaw = jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return jnp.stack([roll, pitch, yaw], axis=-1)


def compute_diagnostic_reward_jax(
    qpos,
    qvel,
    command,
    tau_total,
    tau_res,
    action,
    previous_action,
    target_height: float,
    min_base_height: float = 0.45,
    max_roll_pitch: float = 0.9,
):
    """Return diagnostic reward terms for one env or a batch of envs."""

    qpos = jnp.asarray(qpos)
    qvel = jnp.asarray(qvel, dtype=qpos.dtype)
    command = jnp.asarray(command, dtype=qpos.dtype)
    tau_total = jnp.asarray(tau_total, dtype=qpos.dtype)
    tau_res = jnp.asarray(tau_res, dtype=qpos.dtype)
    action = jnp.asarray(action, dtype=qpos.dtype)
    previous_action = jnp.asarray(previous_action, dtype=qpos.dtype)

    rpy = quaternion_to_rpy_jax(qpos[..., 3:7])
    roll = rpy[..., 0]
    pitch = rpy[..., 1]
    lin_vel_error = jnp.linalg.norm(qvel[..., :2] - command[..., :2], axis=-1)
    yaw_rate_error = qvel[..., 5] - command[..., 5]
    height_error = qpos[..., 2] - target_height
    orientation_penalty = roll * roll + pitch * pitch
    torque_penalty = jnp.mean(jnp.square(tau_total), axis=-1)
    residual_torque_penalty = jnp.mean(jnp.square(tau_res), axis=-1)
    residual_action_penalty = jnp.mean(jnp.square(action), axis=-1)
    action_rate_penalty = jnp.mean(jnp.square(action - previous_action), axis=-1)

    terms = {
        "linear_velocity_tracking": jnp.exp(-4.0 * lin_vel_error * lin_vel_error),
        "yaw_rate_tracking": jnp.exp(-2.0 * yaw_rate_error * yaw_rate_error),
        "base_height": jnp.exp(-20.0 * height_error * height_error),
        "orientation_penalty": orientation_penalty,
        "torque_penalty": torque_penalty,
        "residual_torque_penalty": residual_torque_penalty,
        "residual_action_penalty": residual_action_penalty,
        "action_rate_penalty": action_rate_penalty,
        "linear_velocity_error": lin_vel_error,
        "yaw_rate_error": yaw_rate_error,
        "base_height_error": height_error,
        "roll": roll,
        "pitch": pitch,
        "yaw_rate": qvel[..., 5],
    }
    reward = (
        terms["linear_velocity_tracking"]
        + 0.5 * terms["yaw_rate_tracking"]
        + 0.5 * terms["base_height"]
        - 0.5 * orientation_penalty
        - 1e-4 * torque_penalty
        - 1e-4 * residual_torque_penalty
        - 1e-2 * residual_action_penalty
        - 1e-2 * action_rate_penalty
    )
    done = jnp.logical_or(
        qpos[..., 2] < min_base_height,
        jnp.logical_or(jnp.abs(roll) > max_roll_pitch, jnp.abs(pitch) > max_roll_pitch),
    )
    terms["total"] = reward
    terms["termination_fall"] = done.astype(qpos.dtype)
    return reward, terms, done
