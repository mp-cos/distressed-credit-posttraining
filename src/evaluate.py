"""Evaluation script for trained negotiation agents.

Runs held-out scenarios, computes aggregate metrics, and outputs
representative trajectory traces with verifier breakdown summaries.

Usage:
    python -m distressed_credit_posttraining.evaluate --model checkpoints/grpo/final --n-episodes 50
    python -m distressed_credit_posttraining.evaluate --heuristic --n-episodes 100  # baseline
"""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from ._deps import ensure_distressed_credit_env_importable

ensure_distressed_credit_env_importable()

from distressed_credit_env.models import NegotiationAction, NegotiationObservation
from distressed_credit_env.server.environment import DistressedCreditEnv

from .formatting import SYSTEM_PROMPT, observation_to_prompt
from .verifiers import (
    DEFAULT_WEIGHTS,
    RewardBreakdown,
    constraint_verifier,
    efficiency_verifier,
    format_verifier,
    legality_verifier,
    parser_verifier,
    progress_verifier,
    terminal_verifier,
    tool_use_verifier,
)


def _extract_completion_from_generation_output(output, prompt: str) -> str:
    """Extract completion text across different transformers pipeline formats."""
    if isinstance(output, list) and output:
        first = output[0]
    else:
        first = output

    generated = first.get("generated_text") if isinstance(first, dict) else first

    # Older text-generation pipelines return a single string that may include the prompt.
    if isinstance(generated, str):
        return generated[len(prompt):] if generated.startswith(prompt) else generated

    # Chat-generation style can return a message list.
    if isinstance(generated, list):
        for message in reversed(generated):
            if isinstance(message, dict) and message.get("role") == "assistant":
                return str(message.get("content", ""))
        # Fallback: stringify the last list item if schema is unknown.
        if generated:
            return str(generated[-1])

    return ""


def _heuristic_policy(messages: list[dict]) -> str:
    """Simple heuristic baseline for comparison."""
    return json.dumps({"action_type": "REJECT_PLAN"})


def _score_and_step(
    completion: str,
    env: DistressedCreditEnv,
    weights: dict[str, float],
    recovery_before: float,
) -> tuple[RewardBreakdown, NegotiationObservation]:
    """Score a completion with verifiers, step the env, and return the new obs.

    Always advances the env by exactly one step. If the completion can't be
    parsed, a fallback REJECT_PLAN action is used.

    Returns:
        (breakdown, obs) where obs is the observation after stepping.
    """
    w = weights
    bd = RewardBreakdown(weights_used=dict(w))

    # 1. Format
    fmt = format_verifier(completion)
    bd.scores["format"] = fmt

    # 2. Parse
    action = None
    if fmt.passed:
        parse_result, action = parser_verifier(completion)
        bd.scores["parser"] = parse_result

    # If we can't parse, use fallback action
    if action is None:
        if not fmt.passed:
            # Only format score
            pass
        action = NegotiationAction(action_type="REJECT_PLAN")
        bd.action = action
        obs = env.step(action)
        bd.step_taken = True
        bd.obs = obs
        bd.total = sum(
            vs.score * w.get(name, 0.0) for name, vs in bd.scores.items()
        )
        bd.total = round(bd.total, 4)
        return bd, obs

    bd.action = action

    # 3. Legality (pre-step)
    legality = legality_verifier(action, env)
    bd.scores["legality"] = legality

    # 4. Tool use (stateless)
    tool = tool_use_verifier(action)
    bd.scores["tool_use"] = tool

    # 5. Step the environment
    obs = env.step(action)
    bd.step_taken = True
    bd.obs = obs

    recovery_after = env.current_unsecured_recovery

    # 6. Progress
    progress = progress_verifier(recovery_before, recovery_after, obs.done)
    bd.scores["progress"] = progress

    # 7. Terminal
    terminal = terminal_verifier(obs, env)
    bd.scores["terminal"] = terminal

    # 8. Efficiency
    eff = efficiency_verifier(env.current_round)
    bd.scores["efficiency"] = eff

    # 9. Constraint
    constraint = constraint_verifier(action, obs)
    bd.scores["constraint"] = constraint

    bd.total = sum(
        vs.score * w.get(name, 0.0) for name, vs in bd.scores.items()
    )
    bd.total = round(bd.total, 4)
    return bd, obs


def evaluate(
    policy_fn,
    n_episodes: int = 50,
    seeds: list[int] | None = None,
    weights: dict[str, float] | None = None,
    verbose: bool = False,
) -> dict:
    """Run evaluation episodes and compute aggregate metrics.

    Args:
        policy_fn: Callable(messages: list[dict]) -> str
        n_episodes: Number of episodes to run.
        seeds: Deterministic seeds for held-out scenarios.
        weights: Verifier weights.
        verbose: Print per-episode details.

    Returns:
        Dict with aggregate metrics and representative traces.
    """
    w = weights or DEFAULT_WEIGHTS
    rng = random.Random(9999)
    if seeds is None:
        seeds = [rng.randint(0, 2**31 - 1) for _ in range(n_episodes)]

    env = DistressedCreditEnv()

    # Accumulators
    recoveries: list[float] = []
    outcomes: list[str] = []
    total_rewards: list[float] = []
    turns_per_episode: list[int] = []
    parse_failures: int = 0
    invalid_actions: int = 0
    total_steps: int = 0
    verifier_totals: dict[str, list[float]] = {name: [] for name in w}
    all_episodes: list[dict] = []

    for ep_idx, seed in enumerate(seeds[:n_episodes]):
        obs = env.reset(seed=seed)
        ep_reward = 0.0
        ep_steps = 0
        ep_parse_fails = 0
        ep_invalid = 0

        while not obs.done:
            prompt = observation_to_prompt(obs)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            completion = policy_fn(messages)

            recovery_before = env.current_unsecured_recovery
            bd, obs = _score_and_step(completion, env, w, recovery_before)

            # Track failures
            if "parser" not in bd.scores or (
                "parser" in bd.scores and not bd.scores["parser"].passed
            ):
                ep_parse_fails += 1
            if "legality" in bd.scores and not bd.scores["legality"].passed:
                ep_invalid += 1

            ep_reward += bd.total
            ep_steps += 1

            # Accumulate verifier scores
            for name in w:
                if name in bd.scores:
                    verifier_totals[name].append(bd.scores[name].score)

            if obs.done:
                break

        outcome = env.state.outcome or "UNKNOWN"
        recovery = env.state.final_recovery_rate or 0.0

        recoveries.append(recovery)
        outcomes.append(outcome)
        total_rewards.append(ep_reward)
        turns_per_episode.append(ep_steps)
        parse_failures += ep_parse_fails
        invalid_actions += ep_invalid
        total_steps += ep_steps

        ep_summary = {
            "seed": seed,
            "outcome": outcome,
            "recovery": round(recovery, 4),
            "total_reward": round(ep_reward, 2),
            "steps": ep_steps,
            "parse_failures": ep_parse_fails,
            "invalid_actions": ep_invalid,
        }
        all_episodes.append(ep_summary)

        if verbose:
            status = "OK" if outcome == "CONFIRMED" else "FAIL"
            print(f"  [{ep_idx+1}/{n_episodes}] seed={seed} {status} "
                  f"recovery={recovery:.1%} reward={ep_reward:.1f} steps={ep_steps}")

    # Aggregate metrics
    confirmed = sum(1 for o in outcomes if o == "CONFIRMED")
    metrics = {
        "n_episodes": n_episodes,
        "success_rate": round(confirmed / max(n_episodes, 1), 4),
        "mean_recovery": round(statistics.mean(recoveries), 4) if recoveries else 0.0,
        "median_recovery": round(statistics.median(recoveries), 4) if recoveries else 0.0,
        "std_recovery": round(statistics.stdev(recoveries), 4) if len(recoveries) > 1 else 0.0,
        "mean_reward": round(statistics.mean(total_rewards), 2) if total_rewards else 0.0,
        "mean_turns": round(statistics.mean(turns_per_episode), 1) if turns_per_episode else 0.0,
        "parse_failure_rate": round(parse_failures / max(total_steps, 1), 4),
        "invalid_action_rate": round(invalid_actions / max(total_steps, 1), 4),
        "total_steps": total_steps,
    }

    # Verifier breakdown means
    verifier_means = {}
    for name, scores in verifier_totals.items():
        if scores:
            verifier_means[name] = round(statistics.mean(scores), 4)
    metrics["verifier_means"] = verifier_means

    # Best/worst episodes
    sorted_eps = sorted(all_episodes, key=lambda e: e["total_reward"], reverse=True)
    best = sorted_eps[:3] if len(sorted_eps) >= 3 else sorted_eps
    worst = sorted_eps[-3:] if len(sorted_eps) >= 3 else sorted_eps

    return {
        "metrics": metrics,
        "best_episodes": best,
        "worst_episodes": worst,
        "all_episodes": all_episodes,
    }


def print_report(results: dict) -> None:
    """Print a formatted evaluation report."""
    m = results["metrics"]
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)
    print(f"Episodes:            {m['n_episodes']}")
    print(f"Success rate:        {m['success_rate']:.1%}")
    print(f"Mean recovery:       {m['mean_recovery']:.1%}")
    print(f"Median recovery:     {m['median_recovery']:.1%}")
    print(f"Std recovery:        {m['std_recovery']:.1%}")
    print(f"Mean reward:         {m['mean_reward']:.1f}")
    print(f"Mean turns:          {m['mean_turns']:.1f}")
    print(f"Parse failure rate:  {m['parse_failure_rate']:.1%}")
    print(f"Invalid action rate: {m['invalid_action_rate']:.1%}")

    if m.get("verifier_means"):
        print("\nVerifier Score Means:")
        for name, score in m["verifier_means"].items():
            print(f"  {name:20s} {score:+.2f}")

    print("\nBest Episodes:")
    for ep in results["best_episodes"]:
        print(f"  seed={ep['seed']} recovery={ep['recovery']:.1%} "
              f"reward={ep['total_reward']:.1f} outcome={ep['outcome']}")

    print("\nWorst Episodes:")
    for ep in results["worst_episodes"]:
        print(f"  seed={ep['seed']} recovery={ep['recovery']:.1%} "
              f"reward={ep['total_reward']:.1f} outcome={ep['outcome']}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained negotiation agent")
    parser.add_argument("--model", type=str, default=None, help="Path to trained model checkpoint")
    parser.add_argument("--heuristic", action="store_true", help="Use heuristic baseline policy")
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--output", type=str, default=None, help="Save results as JSON")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.heuristic:
        print("Evaluating heuristic baseline policy...")
        policy_fn = _heuristic_policy
    elif args.model:
        print(f"Loading model from {args.model}...")
        try:
            from transformers import pipeline as hf_pipeline
        except ImportError as exc:
            raise SystemExit("Install transformers: pip install transformers") from exc

        pipe = hf_pipeline("text-generation", model=args.model)

        def model_policy(messages):
            prompt = pipe.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            output = pipe(prompt, max_new_tokens=256, do_sample=False)
            return _extract_completion_from_generation_output(output, prompt)

        policy_fn = model_policy
    else:
        print("No --model or --heuristic specified. Running heuristic baseline.")
        policy_fn = _heuristic_policy

    results = evaluate(policy_fn, n_episodes=args.n_episodes, verbose=args.verbose)
    print_report(results)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
