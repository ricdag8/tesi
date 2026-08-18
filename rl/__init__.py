"""Minimal residual-MPC debugging helpers."""

from mpx.rl.residual_blending import (
    DEFAULT_G1_LEG_JOINT_IDS,
    blend_torques,
    residual_to_torque,
)
from mpx.rl.residual_policy import RandomResidualPolicy, ZeroResidualPolicy
from mpx.rl.brax_rewards import PaperLikeRewardConfig

__all__ = [
    "DEFAULT_G1_LEG_JOINT_IDS",
    "PaperLikeRewardConfig",
    "RandomResidualPolicy",
    "ZeroResidualPolicy",
    "blend_torques",
    "residual_to_torque",
]
