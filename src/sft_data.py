"""Build SFT datasets via rejection sampling from rollout data.

Two use cases:
1. SFT warmup: Hand-crafted expert trajectories to teach the action format.
2. Rejection sampling: Filter rollouts to keep only the best episodes,
   then format as (prompt, completion) pairs for supervised fine-tuning.
"""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ._deps import ensure_distressed_credit_env_importable

ensure_distressed_credit_env_importable()

from .formatting import SYSTEM_PROMPT
from .rollout import EpisodeRecord, StepRecord


def rejection_sample(
    episodes: list[EpisodeRecord],
    top_pct: float = 0.2,
    min_recovery: float = 0.0,
) -> list[EpisodeRecord]:
    """Keep only the top-performing episodes by total reward.

    Args:
        episodes: All rollout episodes.
        top_pct: Fraction of episodes to keep (default top 20%).
        min_recovery: Minimum final recovery rate to include.

    Returns:
        Filtered list of episodes, sorted by total_reward descending.
    """
    filtered = [
        ep for ep in episodes
        if ep.final_recovery is not None and ep.final_recovery >= min_recovery
    ]
    filtered.sort(key=lambda ep: ep.total_reward, reverse=True)
    n_keep = max(1, int(len(filtered) * top_pct))
    return filtered[:n_keep]


def episodes_to_chat_jsonl(
    episodes: list[EpisodeRecord],
    output_path: str | Path,
    max_examples: int | None = None,
) -> int:
    """Convert episodes to chat-format JSONL for SFT training.

    Each step becomes one training example with system + user + assistant messages.
    Compatible with OpenPipe, Axolotl, and TRL SFTTrainer format.

    Returns:
        Number of training examples written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for ep in episodes:
            for step in ep.steps:
                if max_examples is not None and count >= max_examples:
                    return count
                example = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": step.prompt},
                        {"role": "assistant", "content": step.completion},
                    ]
                }
                f.write(json.dumps(example, separators=(",", ":")) + "\n")
                count += 1
    return count


def build_warmup_dataset(
    n_examples: int = 500,
    output_path: str | Path = "data/sft_warmup.jsonl",
    seed: int = 42,
) -> int:
    """Generate a warmup SFT dataset using heuristic expert policy.

    Runs episodes with the built-in suggest_counter_proposal heuristic
    from the env client, producing training data that teaches the model
    the action JSON format and basic negotiation strategy.

    Returns:
        Number of training examples written.
    """
    import random

    from distressed_credit_env.client import DistressedCreditEnvClient
    from distressed_credit_env.models import NegotiationAction
    from distressed_credit_env.server.environment import DistressedCreditEnv

    from .formatting import action_to_text, observation_to_prompt

    if n_examples <= 0:
        return 0

    env = DistressedCreditEnv()
    episodes: list[EpisodeRecord] = []
    rng = random.Random(seed)
    generated_examples = 0

    while generated_examples < n_examples:
        scenario_seed = rng.randint(0, 2**31 - 1)
        obs = env.reset(seed=scenario_seed)
        ep = EpisodeRecord(
            seed=scenario_seed,
            outcome=None,
            final_recovery=None,
            total_reward=0.0,
        )

        while not obs.done and generated_examples < n_examples:
            # Heuristic policy: mix of strategies
            roll = rng.random()
            if obs.implied_unsecured_recovery > 0.55 and obs.round_number >= 5:
                action = NegotiationAction(action_type="ACCEPT_PLAN")
            elif roll < 0.4:
                cp = DistressedCreditEnvClient.suggest_counter_proposal(obs)
                action = NegotiationAction(
                    action_type="COUNTER_PROPOSAL",
                    counter_proposal=cp,
                )
            elif roll < 0.6:
                action = NegotiationAction(action_type="REJECT_PLAN")
            elif roll < 0.75:
                action = NegotiationAction(
                    action_type="FILE_OBJECTION",
                    objection_basis="not_fair_and_equitable",
                )
            elif roll < 0.9:
                action = NegotiationAction(
                    action_type="REQUEST_INFORMATION",
                    information_request="liquidation_analysis",
                )
            else:
                action = NegotiationAction(action_type="SEEK_ALTERNATIVE_PLAN")

            prompt = observation_to_prompt(obs)
            completion = action_to_text(action)
            obs = env.step(action)

            ep.steps.append(
                StepRecord(
                    round_number=obs.round_number,
                    prompt=prompt,
                    completion=completion,
                    reward=obs.reward,
                    done=obs.done,
                )
            )
            generated_examples += 1
            if obs.reward is not None:
                ep.total_reward += obs.reward

        ep.outcome = env.state.outcome
        ep.final_recovery = env.state.final_recovery_rate
        episodes.append(ep)

    return episodes_to_chat_jsonl(episodes, output_path, max_examples=n_examples)


def main() -> None:
    """CLI for warmup dataset generation."""
    parser = argparse.ArgumentParser(description="Generate warmup SFT data")
    parser.add_argument("--n-examples", type=int, default=500)
    parser.add_argument("--output-path", type=str, default="data/sft_warmup.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    n_written = build_warmup_dataset(
        n_examples=args.n_examples,
        output_path=args.output_path,
        seed=args.seed,
    )
    print(f"Wrote {n_written} examples to {args.output_path}")


if __name__ == "__main__":
    main()
