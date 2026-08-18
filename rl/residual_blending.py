from __future__ import annotations

from collections.abc import Sequence

import jax.numpy as jnp


DEFAULT_G1_LEG_JOINT_IDS = tuple(range(12))
DEBUG_LAMBDA_RESIDUALS = (0.0, 0.01, 0.05, 0.1)


def _full_leg_action(action, q, leg_joint_ids):
    """Return a full joint vector while ignoring non-leg residual commands."""

    action = jnp.asarray(action, dtype=q.dtype)
    leg_joint_ids = jnp.asarray(leg_joint_ids, dtype=jnp.int32)
    full_action = jnp.zeros_like(q)

    if action.shape[-1] == leg_joint_ids.shape[0]:
        return full_action.at[leg_joint_ids].set(action)

    if action.shape[-1] == q.shape[-1]:
        return full_action.at[leg_joint_ids].set(action[leg_joint_ids])

    raise ValueError(
        "Residual action must have either one entry per leg joint "
        f"({leg_joint_ids.shape[0]}) or one entry per actuated joint ({q.shape[-1]})."
    )


def residual_to_torque(
    action,
    q,
    dq,
    q_nominal,
    kp,
    kd,
    leg_joint_ids: Sequence[int] = DEFAULT_G1_LEG_JOINT_IDS,
):
    """Map residual joint offsets to a full torque vector.

    The first debug stage only lets the residual affect the G1 leg joints. Arms,
    torso, and any other joints are returned as zero residual torque even when a
    full-size action vector is passed.
    """

    q = jnp.asarray(q)
    dq = jnp.asarray(dq, dtype=q.dtype)
    q_nominal = jnp.asarray(q_nominal, dtype=q.dtype)
    kp = jnp.asarray(kp, dtype=q.dtype)
    kd = jnp.asarray(kd, dtype=q.dtype)
    leg_joint_ids = jnp.asarray(leg_joint_ids, dtype=jnp.int32)

    full_action = _full_leg_action(action, q, leg_joint_ids)
    tau_all = kp * (q_nominal + full_action - q) - kd * dq
    tau_res = jnp.zeros_like(tau_all)
    return tau_res.at[leg_joint_ids].set(tau_all[leg_joint_ids])


def blend_torques(tau_mpc, tau_res, lambda_residual: float, torque_limits=None):
    """Blend nominal MPC torque with residual torque and optionally clip."""

    tau_mpc = jnp.asarray(tau_mpc)
    tau_res = jnp.asarray(tau_res, dtype=tau_mpc.dtype)
    lam = jnp.asarray(lambda_residual, dtype=tau_mpc.dtype)
    tau_total = tau_mpc + lam * tau_res

    if torque_limits is None:
        return tau_total

    torque_limits = jnp.asarray(torque_limits, dtype=tau_total.dtype)
    return jnp.clip(tau_total, -torque_limits, torque_limits)
