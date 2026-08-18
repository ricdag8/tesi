from __future__ import annotations

import jax.numpy as jnp


def quat_to_rotation_matrix_jax(quat):
    """Return world-from-body rotation matrices for MuJoCo wxyz quaternions."""

    quat = jnp.asarray(quat)
    w, x, y, z = jnp.moveaxis(quat, -1, 0)
    row0 = jnp.stack(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        axis=-1,
    )
    row1 = jnp.stack(
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        axis=-1,
    )
    row2 = jnp.stack(
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
        axis=-1,
    )
    return jnp.stack([row0, row1, row2], axis=-2)


def projected_gravity_jax(quat):
    """Project world gravity into the base frame."""

    rotation = quat_to_rotation_matrix_jax(quat)
    gravity = jnp.array([0.0, 0.0, -1.0], dtype=quat.dtype)
    return jnp.einsum("...ji,j->...i", rotation, gravity)


def build_residual_observation_jax(
    qpos,
    qvel,
    command,
    contact,
    gait_phase,
    previous_action,
    tau_mpc=None,
    include_tau_mpc: bool = False,
):
    """Build a JAX residual observation for one env or a batch of envs."""

    qpos = jnp.asarray(qpos)
    qvel = jnp.asarray(qvel, dtype=qpos.dtype)
    command = jnp.asarray(command, dtype=qpos.dtype)
    parts = [
        qvel[..., :3],
        qvel[..., 3:6],
        projected_gravity_jax(qpos[..., 3:7]),
        qpos[..., 7:],
        qvel[..., 6:],
        command,
        jnp.asarray(contact, dtype=qpos.dtype),
        jnp.asarray(gait_phase, dtype=qpos.dtype),
        jnp.asarray(previous_action, dtype=qpos.dtype),
    ]
    if include_tau_mpc and tau_mpc is not None:
        parts.append(jnp.asarray(tau_mpc, dtype=qpos.dtype))
    return jnp.concatenate(parts, axis=-1).astype(jnp.float32)
