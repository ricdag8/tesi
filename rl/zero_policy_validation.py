from __future__ import annotations

from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class ZeroPolicyValidationResult:
    """Summary of a single-environment, pure-MPC validation rollout."""

    steps_requested: int
    steps_completed: int
    terminated_early: bool
    mean_reward: float
    min_base_height: float
    max_base_height: float
    max_tau_mpc_norm: float
    max_tau_residual_norm: float
    max_tau_total_error: float

    def as_dict(self) -> dict[str, int | float | bool]:
        return asdict(self)


def _scalar(value) -> float:
    return float(np.asarray(jax.device_get(value)))


def _array(value) -> np.ndarray:
    return np.asarray(jax.device_get(value))


def run_zero_policy_mpc_validation(
    env,
    *,
    num_steps: int,
    seed: int = 0,
    print_every: int = 10,
    torque_atol: float = 1.0e-5,
    min_mpc_torque_norm: float = 1.0e-6,
    fail_on_early_done: bool = True,
    use_jit: bool = True,
) -> ZeroPolicyValidationResult:
    """Runs one environment with a fixed zero action and pure MPC torques.

    This is deliberately a baseline validation, not a PPO update: no policy
    parameters are created or trained.  Requiring ``lambda_residual == 0`` is
    important because the current residual PD mapping is not zero-centred;
    a zero action alone can still produce a non-zero residual torque.
    """

    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if torque_atol < 0.0:
        raise ValueError("torque_atol must be non-negative")
    if float(env.lambda_residual) != 0.0:
        raise ValueError(
            "Pure-MPC zero-policy validation requires lambda_residual=0. "
            "A zero action alone does not disable the current residual PD branch."
        )

    reset_fn = jax.jit(env.reset) if use_jit else env.reset
    step_fn = jax.jit(env.step) if use_jit else env.step
    state = reset_fn(jax.random.PRNGKey(seed))
    zero_action = jnp.zeros((env.action_size,), dtype=jnp.float32)

    rewards: list[float] = []
    base_heights: list[float] = []
    max_tau_mpc_norm = 0.0
    max_tau_residual_norm = 0.0
    max_tau_total_error = 0.0
    terminated_early = False

    for step_index in range(num_steps):
        state = step_fn(state, zero_action)
        jax.block_until_ready(state.reward)

        qpos = _array(state.pipeline_state.qpos)
        qvel = _array(state.pipeline_state.qvel)
        tau_mpc = _array(state.info["tau_mpc"])
        tau_residual = _array(state.info["tau_residual"])
        tau_total = _array(state.info["tau_total"])

        if not all(
            np.all(np.isfinite(value))
            for value in (qpos, qvel, tau_mpc, tau_residual, tau_total)
        ):
            raise AssertionError(
                f"Non-finite state or torque detected at zero-policy step {step_index + 1}."
            )

        tau_total_error = float(np.max(np.abs(tau_total - tau_mpc)))
        if tau_total_error > torque_atol:
            raise AssertionError(
                "Pure-MPC invariant violated at step "
                f"{step_index + 1}: max|tau_total - tau_mpc|="
                f"{tau_total_error:.3e} > {torque_atol:.3e}."
            )

        reward = _scalar(state.reward)
        base_height = float(qpos[2])
        tau_mpc_norm = float(np.linalg.norm(tau_mpc))
        tau_residual_norm = float(np.linalg.norm(tau_residual))
        contact_count = float(np.sum(_array(state.info["contact"])))

        rewards.append(reward)
        base_heights.append(base_height)
        max_tau_mpc_norm = max(max_tau_mpc_norm, tau_mpc_norm)
        max_tau_residual_norm = max(max_tau_residual_norm, tau_residual_norm)
        max_tau_total_error = max(max_tau_total_error, tau_total_error)

        if print_every > 0 and (
            step_index == 0
            or (step_index + 1) % print_every == 0
            or step_index + 1 == num_steps
        ):
            print(
                "[zero-policy] "
                f"step={step_index + 1:04d} reward={reward:+.3f} "
                f"z={base_height:.3f} contacts={contact_count:.0f} "
                f"||tau_mpc||={tau_mpc_norm:.3f} "
                f"max|tau_total-tau_mpc|={tau_total_error:.3e}",
                flush=True,
            )

        done = _scalar(state.done) > 0.5
        if done:
            terminated_early = step_index + 1 < num_steps
            break

    steps_completed = len(rewards)
    result = ZeroPolicyValidationResult(
        steps_requested=num_steps,
        steps_completed=steps_completed,
        terminated_early=terminated_early,
        mean_reward=float(np.mean(rewards)),
        min_base_height=float(np.min(base_heights)),
        max_base_height=float(np.max(base_heights)),
        max_tau_mpc_norm=max_tau_mpc_norm,
        max_tau_residual_norm=max_tau_residual_norm,
        max_tau_total_error=max_tau_total_error,
    )

    if max_tau_mpc_norm <= min_mpc_torque_norm:
        raise AssertionError(
            "The MPC torque stayed numerically zero for the entire rollout: "
            f"max ||tau_mpc||={max_tau_mpc_norm:.3e}."
        )
    if fail_on_early_done and terminated_early:
        raise AssertionError(
            "The pure-MPC rollout terminated early after "
            f"{steps_completed}/{num_steps} steps (minimum base height "
            f"{result.min_base_height:.3f} m)."
        )

    return result
