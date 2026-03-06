"""Generate rollout trajectories from the DistressedCreditEnv.

A rollout is a complete episode: reset -> step -> step -> ... -> done.
Each step records (observation, action, reward) for training data.

Supports grouped trajectory generation: K candidate trajectories per
scenario seed, useful for GRPO-style training and candidate comparison.
"""
# ruff: noqa: E402

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from ._deps import ensure_distressed_credit_env_importable

ensure_distressed_credit_env_importable()

from distressed_credit_env.models import NegotiationAction
from distressed_credit_env.server.environment import DistressedCreditEnv

from .formatting import (
    SYSTEM_PROMPT,
    action_to_text,
    observation_to_prompt,
    parse_action_from_text,
)


@dataclass
class StepRecord:
    round_number: int
    prompt: str
    completion: str
    reward: Optional[float]
    done: bool
    verifier_breakdown: Optional[dict] = None


@dataclass
class EpisodeRecord:
    seed: int
    outcome: Optional[str]
    final_recovery: Optional[float]
    total_reward: float
    steps: list[StepRecord] = field(default_factory=list)
    group_id: Optional[int] = None  # which candidate in a grouped rollout
    verifier_summary: Optional[dict] = None


@dataclass
class GroupedRollout:
    """K candidate trajectories for the same scenario seed."""
    seed: int
    candidates: list[EpisodeRecord] = field(default_factory=list)

    @property
    def best(self) -> Optional[EpisodeRecord]:
        if not self.candidates:
            return None
        return max(self.candidates, key=lambda ep: ep.total_reward)

    @property
    def worst(self) -> Optional[EpisodeRecord]:
        if not self.candidates:
            return None
        return min(self.candidates, key=lambda ep: ep.total_reward)

    @property
    def reward_spread(self) -> float:
        if len(self.candidates) < 2:
            return 0.0
        rewards = [ep.total_reward for ep in self.candidates]
        return max(rewards) - min(rewards)


def run_episode_with_policy(
    env: DistressedCreditEnv,
    policy_fn,
    seed: Optional[int] = None,
    group_id: Optional[int] = None,
) -> EpisodeRecord:
    """Run a single episode using a callable policy.

    Args:
        env: The environment instance.
        policy_fn: Callable that takes (messages: list[dict]) -> str.
            Should return a JSON string representing the action.
        seed: Random seed for scenario generation.
        group_id: Optional candidate index within a grouped rollout.

    Returns:
        EpisodeRecord with the full trajectory.
    """
    if seed is None:
        seed = random.randint(0, 2**31 - 1)

    obs = env.reset(seed=seed)
    episode = EpisodeRecord(
        seed=seed, outcome=None, final_recovery=None,
        total_reward=0.0, group_id=group_id,
    )

    while not obs.done:
        prompt = observation_to_prompt(obs)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        completion_text = policy_fn(messages)

        action = parse_action_from_text(completion_text)
        if action is None:
            action = NegotiationAction(action_type="REJECT_PLAN")
            completion_text = action_to_text(action)

        obs = env.step(action)

        episode.steps.append(
            StepRecord(
                round_number=obs.round_number,
                prompt=prompt,
                completion=completion_text,
                reward=obs.reward,
                done=obs.done,
            )
        )

        if obs.reward is not None:
            episode.total_reward += obs.reward

    episode.outcome = env.state.outcome
    episode.final_recovery = env.state.final_recovery_rate
    return episode


def generate_rollouts(
    n_episodes: int,
    policy_fn,
    seeds: Optional[list[int]] = None,
) -> list[EpisodeRecord]:
    """Generate multiple rollout episodes.

    Args:
        n_episodes: Number of episodes to generate.
        policy_fn: Callable that takes (messages: list[dict]) -> str.
        seeds: Optional list of seeds. If None, random seeds are used.

    Returns:
        List of EpisodeRecord.
    """
    env = DistressedCreditEnv()
    if seeds is None:
        seeds = [random.randint(0, 2**31 - 1) for _ in range(n_episodes)]

    episodes = []
    for seed in seeds[:n_episodes]:
        ep = run_episode_with_policy(env, policy_fn, seed=seed)
        episodes.append(ep)
    return episodes


def generate_grouped_rollouts(
    seeds: list[int],
    policy_fn,
    group_size: int = 8,
) -> list[GroupedRollout]:
    """Generate grouped candidate trajectories per scenario.

    For each seed, runs group_size episodes with the same initial scenario
    but potentially different model outputs (due to sampling). Useful for
    GRPO-style training and candidate comparison.

    A fresh DistressedCreditEnv is created for each candidate to ensure
    complete isolation between rollouts.

    Args:
        seeds: List of scenario seeds.
        policy_fn: Callable that takes (messages: list[dict]) -> str.
        group_size: Number of candidate trajectories per seed.

    Returns:
        List of GroupedRollout, one per seed.
    """
    groups = []

    for seed in seeds:
        group = GroupedRollout(seed=seed)
        for k in range(group_size):
            env = DistressedCreditEnv()
            ep = run_episode_with_policy(env, policy_fn, seed=seed, group_id=k)
            group.candidates.append(ep)
        groups.append(group)

    return groups


def save_rollouts(episodes: list[EpisodeRecord], path: str | Path) -> None:
    """Save rollout episodes to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(asdict(ep)) + "\n")


def load_rollouts(path: str | Path) -> list[EpisodeRecord]:
    """Load rollout episodes from a JSONL file.

    Handles forward/backward compatibility: ignores unknown fields in
    StepRecord and EpisodeRecord so old/new data files can be loaded.
    """
    step_fields = {f.name for f in StepRecord.__dataclass_fields__.values()}
    ep_fields = {f.name for f in EpisodeRecord.__dataclass_fields__.values()}
    episodes = []
    with open(path, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                d = json.loads(line)
                d["steps"] = [
                    StepRecord(**{k: v for k, v in s.items() if k in step_fields})
                    for s in d.get("steps", [])
                ]
                ep_data = {k: v for k, v in d.items() if k in ep_fields}
                episodes.append(EpisodeRecord(**ep_data))
            except (json.JSONDecodeError, TypeError) as exc:
                print(f"Warning: skipping malformed line {line_num}: {exc}")
    return episodes


def save_grouped_rollouts(groups: list[GroupedRollout], path: str | Path) -> None:
    """Save grouped rollouts to a JSONL file (one line per group)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for group in groups:
            f.write(json.dumps(asdict(group)) + "\n")
