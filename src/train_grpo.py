"""Stage 2: Online RL via GRPO against the distressed credit environment.

This is the core training loop where the model learns decision-making through
multi-turn environment interaction with structured verifier-based rewards.

Supports:
- Single-turn mode: pipeline validation / smoke test (default without --use-env-factory)
- Multi-turn mode: recommended default, full negotiation trajectories (--use-env-factory)
- Structured verifier rewards: decomposed, auditable feedback (--use-verifiers)
- Grouped candidate generation: K trajectories per scenario seed

Uses TRL's GRPOTrainer with DAPO-style config (no KL penalty, higher clip,
token-level loss) which converges ~2x faster than vanilla GRPO.

Usage:
    # Recommended: multi-turn with verifiers
    python -m distressed_credit_posttraining.train_grpo --config configs/grpo_multiturn.yaml

    # Debug / smoke test: single-turn, small dataset
    python -m distressed_credit_posttraining.train_grpo --config configs/debug.yaml

    # CoreWeave 8xH100 production run:
    accelerate launch --num_processes 8 -m distressed_credit_posttraining.train_grpo --config configs/grpo_coreweave.yaml
"""

from __future__ import annotations

import argparse
import inspect
import random

import yaml

from ._deps import ensure_distressed_credit_env_importable

ensure_distressed_credit_env_importable()


def _trainer_supports_environment_factory(trainer_cls) -> bool:
    """Return whether a GRPOTrainer class supports environment_factory."""
    try:
        signature = inspect.signature(trainer_cls.__init__)
    except (TypeError, ValueError):
        return False
    return "environment_factory" in signature.parameters


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Online RL (GRPO) on DistressedCreditEnv")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--model", type=str, default="checkpoints/sft/final")
    parser.add_argument("--output-dir", type=str, default="checkpoints/grpo")
    parser.add_argument("--seeds", type=int, default=1000, help="Number of scenario seeds")
    parser.add_argument("--num-generations", type=int, default=8,
                        help="Rollouts per prompt (group size for candidate comparison)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--max-prompt-length", type=int, default=1024)
    parser.add_argument("--beta", type=float, default=0.0, help="KL penalty (0.0 = DAPO-style)")
    parser.add_argument("--report-to", type=str, default="none", help="'wandb' or 'none'")
    parser.add_argument("--use-env-factory", action="store_true",
                        help="Multi-turn mode (recommended). Requires TRL with environment_factory support")
    parser.add_argument("--use-verifiers", action="store_true",
                        help="Use structured verifier reward stack (recommended)")
    parser.add_argument("--verifier-weights", type=str, default=None,
                        help="Path to verifier weights YAML")
    args = parser.parse_args()

    if args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        for k, v in cfg.items():
            attr = k.replace("-", "_")
            if hasattr(args, attr):
                setattr(args, attr, v)
            else:
                print(f"Warning: config key '{k}' not recognized, ignoring")

    # Load verifier weights if specified
    verifier_weights = None
    if args.use_verifiers:
        if args.verifier_weights:
            with open(args.verifier_weights, encoding="utf-8") as f:
                verifier_weights = yaml.safe_load(f)
        else:
            from .verifiers import DEFAULT_WEIGHTS
            verifier_weights = dict(DEFAULT_WEIGHTS)

    # ---- Heavy imports ----
    try:
        import torch
        from datasets import Dataset
        from transformers import AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing training dependencies. Install with:\n"
            "  pip install -e \"./distressed-credit-posttraining[train]\""
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA device detected. GRPO training requires a GPU.")

    use_bf16 = torch.cuda.is_bf16_supported()

    from distressed_credit_env.server.environment import DistressedCreditEnv

    from .formatting import (
        build_chat_messages,
        observation_to_prompt,
        parse_action_from_text,
    )

    mode_label = "multi-turn" if args.use_env_factory else "single-turn (debug/smoke-test)"
    reward_label = "structured verifiers" if args.use_verifiers else "legacy scalar"
    print("Stage 2: Online RL (GRPO)")
    print(f"  Model:       {args.model}")
    print(f"  Output:      {args.output_dir}")
    print(f"  Mode:        {mode_label}")
    print(f"  Reward:      {reward_label}")
    print(f"  Scenarios:   {args.seeds}, Generations/prompt: {args.num_generations}")
    print(f"  KL beta:     {args.beta} ({'DAPO-style (no KL)' if args.beta == 0.0 else 'vanilla GRPO'})")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # ---- Build prompt dataset ----
    rng = random.Random(42)
    scenario_seeds = [rng.randint(0, 2**31 - 1) for _ in range(args.seeds)]

    prompts = []
    seed_list = []
    for seed in scenario_seeds:
        env = DistressedCreditEnv()
        obs = env.reset(seed=seed)
        messages = build_chat_messages(obs)
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompts.append(prompt_text)
        seed_list.append(seed)

    dataset = Dataset.from_dict({"prompt": prompts, "seed": seed_list})

    # ---- Reward function ----
    if args.use_verifiers:
        from .verifiers import score_step_with_verifiers

        def reward_fn(completions, seed, **kwargs):
            """Structured verifier reward: decomposed, auditable, configurable."""
            rewards = []
            eval_env = DistressedCreditEnv()
            for completion_msgs, s in zip(completions, seed):
                if isinstance(completion_msgs, list):
                    completion_text = completion_msgs[-1]["content"] if completion_msgs else ""
                else:
                    completion_text = str(completion_msgs)

                eval_env.reset(seed=s)
                bd = score_step_with_verifiers(completion_text, eval_env, weights=verifier_weights)
                rewards.append(bd.total)
            return rewards
    else:
        def reward_fn(completions, seed, **kwargs):
            """Legacy scalar reward for backward compatibility."""
            rewards = []
            eval_env = DistressedCreditEnv()
            for completion_msgs, s in zip(completions, seed):
                if isinstance(completion_msgs, list):
                    completion_text = completion_msgs[-1]["content"] if completion_msgs else ""
                else:
                    completion_text = str(completion_msgs)

                eval_env.reset(seed=s)

                action = parse_action_from_text(completion_text)
                if action is None:
                    rewards.append(-50.0)
                    continue

                obs = eval_env.step(action)
                if obs.done and obs.reward is not None:
                    reward = obs.reward
                    if (action.action_type == "ACCEPT_PLAN"
                            and obs.implied_unsecured_recovery < 0.25):
                        reward -= 20.0
                    rewards.append(reward)
                else:
                    baseline = min(
                        obs.liquidation_value / obs.unsecured_face_value, 0.5
                    )
                    shaping = (obs.implied_unsecured_recovery - baseline) * 50.0
                    if action.action_type == "FILE_OBJECTION":
                        shaping += 2.0
                    elif action.action_type == "COUNTER_PROPOSAL":
                        shaping += 1.0
                    rewards.append(shaping)

            return rewards

    # ---- Multi-turn environment factory (recommended default) ----
    env_factory = None
    if args.use_env_factory:
        _verifier_weights = verifier_weights
        _use_verifiers = args.use_verifiers

        if _use_verifiers:
            from .verifiers import (
                constraint_verifier,
                efficiency_verifier,
                format_verifier,
                legality_verifier,
                parser_verifier,
                progress_verifier,
                terminal_verifier,
                tool_use_verifier,
            )

        class NegotiationEnvForTRL:
            """Wraps DistressedCreditEnv as a TRL environment_factory target.

            TRL creates one instance per rollout. Public methods become tools
            the model can call. reset() is called automatically.

            When verifiers are enabled, per-step scores are accumulated and
            combined with terminal/efficiency scores at episode end.
            """
            def reset(self, seed: int = 42, **kwargs) -> str:
                self._env = DistressedCreditEnv()
                obs = self._env.reset(seed=seed)
                self._last_obs = obs
                self._step_scores: list[float] = []
                self._n_parse_failures = 0
                return observation_to_prompt(obs)

            def negotiate(self, action_json: str) -> str:
                """Submit a negotiation action as JSON and receive the next observation.

                Args:
                    action_json: JSON string with action_type and optional parameters.

                Returns:
                    Text description of the resulting observation.
                """
                if _use_verifiers:
                    return self._negotiate_with_verifiers(action_json)
                return self._negotiate_legacy(action_json)

            def _negotiate_legacy(self, action_json: str) -> str:
                action = parse_action_from_text(action_json)
                if action is None:
                    self._n_parse_failures += 1
                    return "ERROR: Could not parse action JSON. Please provide valid JSON with 'action_type'."
                obs = self._env.step(action)
                self._last_obs = obs
                if obs.done:
                    outcome = self._env.state.outcome or "UNKNOWN"
                    recovery = self._env.state.final_recovery_rate or 0.0
                    return (
                        f"EPISODE COMPLETE — Outcome: {outcome}, "
                        f"Recovery: {recovery:.1%}, Reward: {obs.reward}"
                    )
                return observation_to_prompt(obs)

            def _negotiate_with_verifiers(self, action_json: str) -> str:
                """Negotiate with per-step verifier scoring."""
                w = _verifier_weights or {}
                step_score = 0.0

                # Format check
                fmt = format_verifier(action_json)
                step_score += fmt.score * w.get("format", 1.0)
                if not fmt.passed:
                    self._n_parse_failures += 1
                    self._step_scores.append(step_score)
                    return "ERROR: Invalid JSON format. Please provide valid JSON with 'action_type'."

                # Parse check
                parse_result, action = parser_verifier(action_json)
                step_score += parse_result.score * w.get("parser", 1.0)
                if action is None:
                    self._n_parse_failures += 1
                    self._step_scores.append(step_score)
                    return "ERROR: Could not parse action. Ensure 'action_type' is one of: ACCEPT_PLAN, REJECT_PLAN, COUNTER_PROPOSAL, FILE_OBJECTION, REQUEST_INFORMATION, SEEK_ALTERNATIVE_PLAN."

                # Legality check (pre-step)
                legality = legality_verifier(action, self._env)
                step_score += legality.score * w.get("legality", 1.0)

                # Tool use check
                tool = tool_use_verifier(action)
                step_score += tool.score * w.get("tool_use", 0.5)

                # Capture recovery before step
                recovery_before = self._env.current_unsecured_recovery

                # Execute step
                obs = self._env.step(action)
                self._last_obs = obs

                recovery_after = self._env.current_unsecured_recovery

                # Progress check
                progress = progress_verifier(recovery_before, recovery_after, obs.done)
                step_score += progress.score * w.get("progress", 1.0)

                # Constraint check
                constraint = constraint_verifier(action, obs)
                step_score += constraint.score * w.get("constraint", 1.0)

                self._step_scores.append(round(step_score, 4))

                if obs.done:
                    outcome = self._env.state.outcome or "UNKNOWN"
                    recovery = self._env.state.final_recovery_rate or 0.0
                    return (
                        f"EPISODE COMPLETE — Outcome: {outcome}, "
                        f"Recovery: {recovery:.1%}, Reward: {obs.reward}"
                    )
                return observation_to_prompt(obs)

        env_factory = NegotiationEnvForTRL

        if _use_verifiers:
            def multiturn_reward_fn(environments, **kwargs):
                """Multi-turn reward: accumulated step verifiers + terminal + efficiency."""
                rewards = []
                w = _verifier_weights or {}
                for env_wrapper in environments:
                    if not hasattr(env_wrapper, "_env") or env_wrapper._env is None:
                        rewards.append(-50.0)
                        continue

                    env = env_wrapper._env
                    state = env.state

                    if state.final_recovery_rate is None:
                        rewards.append(-50.0)
                        continue

                    # Terminal verifier
                    term = terminal_verifier(env_wrapper._last_obs, env)
                    term_score = term.score * w.get("terminal", 1.0)

                    # Efficiency verifier
                    eff = efficiency_verifier(env.current_round)
                    eff_score = eff.score * w.get("efficiency", 0.3)

                    # Sum of accumulated per-step verifier scores
                    step_sum = sum(env_wrapper._step_scores) if env_wrapper._step_scores else 0.0

                    total = term_score + eff_score + step_sum
                    rewards.append(round(total, 4))
                return rewards
        else:
            def multiturn_reward_fn(environments, **kwargs):
                """Multi-turn legacy reward: terminal episode outcome."""
                rewards = []
                for env_wrapper in environments:
                    if not hasattr(env_wrapper, "_env") or env_wrapper._env is None:
                        rewards.append(-50.0)
                        continue
                    state = env_wrapper._env.state
                    if state.final_recovery_rate is not None:
                        obs = env_wrapper._last_obs
                        reward = obs.reward if obs.reward is not None else 0.0
                        rewards.append(reward)
                    else:
                        rewards.append(-50.0)
                return rewards

        reward_fn = multiturn_reward_fn

    # ---- GRPO Config (DAPO-style by default) ----
    grpo_config = GRPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_prompt_length=args.max_prompt_length,
        learning_rate=args.lr,
        beta=args.beta,
        scale_rewards=False,  # DAPO: don't normalize rewards
        logging_steps=5,
        save_strategy="steps",
        save_steps=100,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        report_to=args.report_to,
    )

    # ---- Trainer ----
    trainer_kwargs = dict(
        model=args.model,
        args=grpo_config,
        reward_funcs=[reward_fn],
        train_dataset=dataset,
    )
    trainer_signature = inspect.signature(GRPOTrainer.__init__)
    if "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_signature.parameters:
        trainer_kwargs["tokenizer"] = tokenizer

    if env_factory is not None:
        if not _trainer_supports_environment_factory(GRPOTrainer):
            raise SystemExit(
                "This TRL version does not support multi-turn training via environment_factory.\n"
                "Upgrade TRL (recommended) or run without --use-env-factory for single-turn smoke tests."
            )
        trainer_kwargs["environment_factory"] = env_factory

    trainer = GRPOTrainer(**trainer_kwargs)

    trainer.train()
    trainer.save_model(args.output_dir + "/final")
    print(f"Stage 2 (Online RL) complete. Model saved to {args.output_dir}/final")


if __name__ == "__main__":
    main()
