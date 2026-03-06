"""Stage 3: Cleanup RS-SFT (Rejection-Sampled Supervised Fine-Tuning).

This is NOT reinforcement learning. It is a distillation / cleanup pass:
1. Generate trajectories from the RL-trained policy
2. Keep only high-quality episodes (rejection sampling)
3. Convert to chat JSONL
4. Fine-tune briefly to smooth out noisy RL artifacts

Use this as an optional final step after Stage 2 (online RL) to produce
a cleaner model for deployment.

Usage:
    # Generate rollouts from RL-trained model, then cleanup:
    python -m distressed_credit_posttraining.train_cleanup_sft \
        --rollout-data data/rl_rollouts.jsonl \
        --model checkpoints/grpo/final \
        --output-dir checkpoints/cleanup_sft \
        --top-pct 0.2

    # Or with a config:
    python -m distressed_credit_posttraining.train_cleanup_sft --config configs/cleanup_sft.yaml
"""

from __future__ import annotations

import argparse

import yaml


def main():
    parser = argparse.ArgumentParser(
        description="Stage 3: Cleanup RS-SFT (NOT RL — rejection-sampled fine-tuning)"
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--rollout-data", type=str, default="data/rl_rollouts.jsonl",
                        help="JSONL rollout data from the RL-trained policy")
    parser.add_argument("--model", type=str, default="checkpoints/grpo/final",
                        help="Model to fine-tune (typically the RL checkpoint)")
    parser.add_argument("--output-dir", type=str, default="checkpoints/cleanup_sft")
    parser.add_argument("--top-pct", type=float, default=0.2,
                        help="Fraction of episodes to keep (rejection sampling)")
    parser.add_argument("--min-recovery", type=float, default=0.3,
                        help="Minimum recovery rate to include")
    parser.add_argument("--epochs", type=int, default=1,
                        help="Keep short to avoid overfitting")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6,
                        help="Lower than SFT warmup to preserve RL gains")
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--report-to", type=str, default="none")
    args = parser.parse_args()

    if args.config:
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        for k, v in cfg.items():
            attr = k.replace("-", "_")
            if hasattr(args, attr):
                setattr(args, attr, v)

    # Step 1: Load rollouts and rejection-sample
    from .rollout import load_rollouts
    from .sft_data import episodes_to_chat_jsonl, rejection_sample

    print(f"Loading rollouts from {args.rollout_data}...")
    episodes = load_rollouts(args.rollout_data)
    print(f"  Total episodes: {len(episodes)}")

    best = rejection_sample(episodes, top_pct=args.top_pct, min_recovery=args.min_recovery)
    print(f"  After rejection sampling (top {args.top_pct:.0%}, min recovery {args.min_recovery:.0%}): "
          f"{len(best)} episodes")

    cleanup_data_path = args.output_dir + "/cleanup_data.jsonl"
    n_written = episodes_to_chat_jsonl(best, cleanup_data_path)
    print(f"  Wrote {n_written} training examples to {cleanup_data_path}")

    if n_written == 0:
        raise SystemExit(
            "No training examples after filtering. "
            "Adjust --top-pct or --min-recovery and re-run."
        )

    # Step 2: Fine-tune (same as train_sft but with lower LR and fewer epochs)
    try:
        import inspect
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing training dependencies. Install with:\n"
            "  pip install -e \"./distressed-credit-posttraining[train]\""
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA device detected.")

    use_bf16 = torch.cuda.is_bf16_supported()

    print("\nStarting cleanup SFT (this is NOT RL)...")
    print(f"  Model: {args.model}")
    print(f"  LR: {args.lr} (lower than warmup to preserve RL gains)")
    print(f"  Epochs: {args.epochs}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )

    peft_config = LoraConfig(
        r=32,  # Lower rank for cleanup
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset("json", data_files=cleanup_data_path, split="train")

    def format_chat(sample):
        messages = sample["messages"]
        if messages and isinstance(messages[0], dict):
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        return [
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            for msgs in messages
        ]

    config_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=args.lr,
        logging_steps=10,
        save_strategy="epoch",
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        report_to=args.report_to,
    )
    sft_config_signature = inspect.signature(SFTConfig.__init__)
    if "max_seq_length" in sft_config_signature.parameters:
        config_kwargs["max_seq_length"] = args.max_seq_length
    elif "max_length" in sft_config_signature.parameters:
        config_kwargs["max_length"] = args.max_seq_length

    training_args = SFTConfig(**config_kwargs)

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=dataset,
        formatting_func=format_chat,
        peft_config=peft_config,
    )
    trainer_signature = inspect.signature(SFTTrainer.__init__)
    if "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_signature.parameters:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    trainer.train()
    trainer.save_model(args.output_dir + "/final")
    print(f"\nCleanup RS-SFT complete. Model saved to {args.output_dir}/final")
    print("NOTE: This was supervised fine-tuning on filtered trajectories, NOT RL.")


if __name__ == "__main__":
    main()
