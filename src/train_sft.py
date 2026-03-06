"""SFT warmup training script.

Fine-tunes a base model on expert trajectories so it learns the action
JSON format and basic negotiation strategy before GRPO.

Usage:
    python -m distressed_credit_posttraining.train_sft --config configs/sft.yaml
    python -m distressed_credit_posttraining.train_sft --model Qwen/Qwen2.5-7B-Instruct --data data/sft_warmup.jsonl
"""

from __future__ import annotations

import argparse
import inspect

import yaml


def main():
    parser = argparse.ArgumentParser(description="SFT warmup training")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--data", type=str, default="data/sft_warmup.jsonl")
    parser.add_argument("--output-dir", type=str, default="checkpoints/sft")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--report-to", type=str, default="none", help="'wandb' or 'none'")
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

    # ---- Imports (heavy, so deferred) ----
    try:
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
        raise SystemExit("No CUDA device detected. SFT training requires a GPU.")

    use_bf16 = torch.cuda.is_bf16_supported()

    print(f"Loading model: {args.model}")
    print(f"Training data: {args.data}")
    print(f"Output: {args.output_dir}")

    # ---- Quantization (4-bit for fitting on single GPU during dev) ----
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

    # ---- LoRA ----
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )

    # ---- Dataset ----
    dataset = load_dataset("json", data_files=args.data, split="train")

    def format_chat(sample):
        """Format chat messages for SFT across TRL versions."""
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

    # ---- Trainer ----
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
    print(f"SFT training complete. Model saved to {args.output_dir}/final")


if __name__ == "__main__":
    main()
