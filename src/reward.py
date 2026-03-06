"""Reward function wrappers for GRPO training.

Supports two modes:
1. Legacy scalar reward (backward compatible with existing training runs)
2. Structured verifier-based reward (recommended — see verifiers.py)

The verifier mode decomposes reward into auditable components (format, parser,
legality, progress, terminal, efficiency, constraint) with configurable weights.
"""
# ruff: noqa: E402

from __future__ import annotations

from typing import Optional

from ._deps import ensure_distressed_credit_env_importable

ensure_distressed_credit_env_importable()

from distressed_credit_env.server.environment import DistressedCreditEnv

from .formatting import parse_action_from_text
from .verifiers import (
    DEFAULT_WEIGHTS,
    RewardBreakdown,
    score_episode_with_verifiers,
    score_step_with_verifiers,
)

# Legacy constants (kept for backward compatibility)
PARSE_FAILURE_REWARD = -50.0
LOW_RECOVERY_PENALTY = -20.0
LOW_RECOVERY_THRESHOLD = 0.25


def score_single_step(
    env: DistressedCreditEnv,
    completion: str,
    use_verifiers: bool = False,
    weights: Optional[dict[str, float]] = None,
) -> float | RewardBreakdown:
    """Score a single model completion against the current env state.

    Args:
        env: Environment in current state (step will be executed).
        completion: Raw model output text.
        use_verifiers: If True, returns RewardBreakdown instead of float.
        weights: Verifier weights (only used when use_verifiers=True).

    Returns:
        float reward (legacy) or RewardBreakdown (verifier mode).
    """
    if use_verifiers:
        return score_step_with_verifiers(completion, env, weights=weights)

    # Legacy scalar reward
    action = parse_action_from_text(completion)
    if action is None:
        return PARSE_FAILURE_REWARD

    obs = env.step(action)

    if obs.done and obs.reward is not None:
        reward = obs.reward
        if action.action_type == "ACCEPT_PLAN" and obs.implied_unsecured_recovery < LOW_RECOVERY_THRESHOLD:
            reward += LOW_RECOVERY_PENALTY
        return reward

    return 0.0


def score_episode(
    completions: list[str],
    seed: int,
    use_verifiers: bool = False,
    weights: Optional[dict[str, float]] = None,
) -> float | tuple[RewardBreakdown, list[RewardBreakdown]]:
    """Score a full sequence of completions as one episode.

    Args:
        completions: List of model outputs, one per turn.
        seed: Scenario seed for deterministic replay.
        use_verifiers: If True, returns (episode_summary, step_breakdowns).
        weights: Verifier weights (only used when use_verifiers=True).

    Returns:
        float (legacy) or (RewardBreakdown, list[RewardBreakdown]) (verifier mode).
    """
    if use_verifiers:
        return score_episode_with_verifiers(completions, seed, weights=weights)

    # Legacy scalar reward
    env = DistressedCreditEnv()
    env.reset(seed=seed)

    for completion in completions:
        action = parse_action_from_text(completion)
        if action is None:
            return PARSE_FAILURE_REWARD
        obs = env.step(action)
        if obs.done:
            return obs.reward if obs.reward is not None else 0.0

    return PARSE_FAILURE_REWARD


def grpo_reward_fn(
    completions: list[list[dict]],
    seed: list[int],
    use_verifiers: bool = False,
    weights: Optional[dict[str, float]] = None,
    **kwargs,
) -> list[float]:
    """Batch reward function compatible with TRL GRPOTrainer (trl>=0.15).

    TRL passes completions as list[list[dict]] (chat message format) and
    extra dataset columns as keyword arguments.

    Each (completion, seed) pair represents one rollout against one scenario.
    Resets the env fresh per sample for determinism and thread safety.

    When use_verifiers=True, uses the structured verifier stack and returns
    the weighted total as the scalar reward (verifier breakdowns are logged
    internally but TRL only sees a float).
    """
    rewards = []
    env = DistressedCreditEnv()
    w = weights or DEFAULT_WEIGHTS

    for completion_msgs, s in zip(completions, seed):
        if isinstance(completion_msgs, list):
            last_msg = completion_msgs[-1] if completion_msgs else {}
            completion_text = last_msg.get("content", "") if isinstance(last_msg, dict) else str(last_msg)
        else:
            completion_text = str(completion_msgs)

        env.reset(seed=s)

        if use_verifiers:
            bd = score_step_with_verifiers(completion_text, env, weights=w)
            rewards.append(bd.total)
        else:
            r = score_single_step(env, completion_text)
            rewards.append(r)

    return rewards
