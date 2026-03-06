"""Upload SFT data to OpenPipe for managed fine-tuning (RS-SFT).

This is the managed no-GPU fallback path. OpenPipe handles training and
serves the fine-tuned model via their API.

IMPORTANT: This is rejection-sampled supervised fine-tuning (RS-SFT),
NOT reinforcement learning. The model is trained on curated examples,
not on online environment interaction with policy gradients.

For actual RL, use train_grpo.py (Stage 2).

Usage:
    python -m distressed_credit_posttraining.openpipe_upload --data data/sft_warmup.jsonl --name "distressed-credit-v1"

Requires:
    export OPENPIPE_API_KEY=your_key_here
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Upload training data to OpenPipe for managed fine-tuning (RS-SFT, not RL)"
    )
    parser.add_argument("--data", type=str, required=True, help="Path to JSONL training data")
    parser.add_argument("--name", type=str, default="distressed-credit-v1", help="Fine-tune name")
    parser.add_argument("--base-model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--dry-run", action="store_true", help="Validate data without uploading")
    args = parser.parse_args()

    api_key = os.environ.get("OPENPIPE_API_KEY")
    if not api_key and not args.dry_run:
        print("Error: Set OPENPIPE_API_KEY environment variable")
        return

    # Load and validate data
    data_path = Path(args.data)
    examples = []
    with open(data_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            example = json.loads(line)
            messages = example.get("messages", [])
            if not messages:
                print(f"Warning: line {i+1} has no messages, skipping")
                continue
            roles = [m["role"] for m in messages]
            if "assistant" not in roles:
                print(f"Warning: line {i+1} has no assistant message, skipping")
                continue
            examples.append(example)

    print(f"Validated {len(examples)} training examples from {data_path}")

    if args.dry_run:
        print("Dry run complete. Data looks valid.")
        return

    # Upload via OpenPipe API
    try:
        import requests
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency 'requests'. Install OpenPipe extras first:\n"
            "  pip install -e \"./distressed-credit-posttraining[openpipe]\""
        ) from exc

    print(f"Uploading to OpenPipe as '{args.name}' (managed RS-SFT, not RL)...")

    # Create dataset
    resp = requests.post(
        "https://app.openpipe.ai/api/v1/unstable/dataset",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"name": args.name},
        timeout=60,
    )
    resp.raise_for_status()
    dataset_id = resp.json()["id"]
    print(f"Created dataset: {dataset_id}")

    # Upload entries in batches
    batch_size = 50
    for i in range(0, len(examples), batch_size):
        batch = examples[i : i + batch_size]
        entries = [
            {"messages": ex["messages"], "split": "TRAIN"}
            for ex in batch
        ]
        resp = requests.post(
            "https://app.openpipe.ai/api/v1/unstable/dataset-entry",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"datasetId": dataset_id, "entries": entries},
            timeout=60,
        )
        resp.raise_for_status()
        print(f"  Uploaded {min(i + batch_size, len(examples))}/{len(examples)}")

    # Kick off fine-tune
    resp = requests.post(
        "https://app.openpipe.ai/api/v1/unstable/fine-tune",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "datasetId": dataset_id,
            "slug": args.name,
            "baseModel": args.base_model,
        },
        timeout=60,
    )
    resp.raise_for_status()
    ft_id = resp.json()["id"]
    print(f"Fine-tune started: {ft_id}")
    print(f"Monitor at: https://app.openpipe.ai/fine-tunes/{ft_id}")
    print("\nReminder: This is managed SFT, not RL. For RL, use train_grpo.py.")


if __name__ == "__main__":
    main()
