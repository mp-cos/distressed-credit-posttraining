# Distressed Credit Post-Training

Post-training pipeline that turns a base language model into a Chapter 11 restructuring negotiation agent. Three stages, clearly separated:

| Stage | What It Is | What It Teaches |
|-------|-----------|-----------------|
| **1. SFT Warmup** | Supervised fine-tuning | Action JSON format, negotiation syntax |
| **2. Online RL** (recommended) | GRPO with environment rollouts | Decision-making through environment interaction |
| **3. Cleanup RS-SFT** (optional) | Rejection-sampled SFT (NOT RL) | Smooths noisy RL artifacts via distillation |

## Architecture

```
Stage 1: SFT Warmup          Stage 2: Online RL (GRPO)        Stage 3: Cleanup RS-SFT
                                                                (optional, NOT RL)
┌──────────────────┐         ┌────────────────────────┐       ┌──────────────────┐
│ Heuristic policy │         │ SFT-warmed model       │       │ RL-trained model  │
│ -> expert JSONL  │────────>│ + env interaction      │──────>│ + best episodes   │
│ -> SFTTrainer    │         │ + verifier rewards     │       │ -> SFTTrainer     │
│ (learns format)  │         │ + GRPO policy gradient │       │ (distillation)    │
└──────────────────┘         │ (learns strategy)      │       └──────────────────┘
                             └────────────────────────┘
```

## Key Concepts

**Structured Verifier Rewards**: Instead of a single opaque scalar, reward is decomposed into auditable components:

| Verifier | What It Checks |
|----------|---------------|
| `format` | Valid JSON output |
| `parser` | Parseable into NegotiationAction |
| `legality` | Action is legal in current env state |
| `tool_use` | Required fields correctly provided |
| `progress` | Recovery improvement per step |
| `terminal` | Final episode outcome quality |
| `efficiency` | Penalizes excessive rounds |
| `constraint` | Hard constraint violations |

Each verifier returns a named score. Final reward = weighted sum (weights in `configs/verifier_weights.yaml`).

**Multi-turn is the default**: The model generates full negotiation trajectories against the environment. Single-turn mode exists for pipeline validation / smoke tests only.

**Online RL vs. RS-SFT**: These are fundamentally different. RL updates the policy via gradients from environment rewards. RS-SFT is supervised fine-tuning on filtered data — useful for cleanup but not a substitute for RL.

## Quickstart

### Prerequisites

```bash
pip install -e ./distressed_credit_env
pip install -e ./distressed-credit-posttraining
pip install -e "./distressed-credit-posttraining[train]"        # GPU training
pip install -e "./distressed-credit-posttraining[monitoring]"   # optional wandb
```

### Preflight (recommended)

```bash
# Core checks (imports + one env reset/step)
distressed-credit-preflight

# Strict checks for RL training readiness (deps + CUDA + TRL API support)
distressed-credit-preflight --require-train
```

### Recommended Path

```bash
cd distressed-credit-posttraining

# Stage 1: Generate warmup data + SFT
distressed-credit-build-warmup --n-examples 500 --output-path data/sft_warmup.jsonl
distressed-credit-train-sft --config configs/sft.yaml

# Stage 2: Online RL (multi-turn with verifiers)
distressed-credit-train-grpo --config configs/grpo_multiturn.yaml

# Evaluate
distressed-credit-evaluate --model checkpoints/grpo/final --n-episodes 50 --verbose

# Stage 3 (optional): Cleanup RS-SFT
distressed-credit-train-cleanup --config configs/cleanup_sft.yaml
```

### Fastest Baseline (no GPU, managed)

```bash
# Generate warmup data
distressed-credit-build-warmup --n-examples 500 --output-path data/sft_warmup.jsonl

# Upload to OpenPipe for managed SFT (not RL)
export OPENPIPE_API_KEY=your_key_here
distressed-credit-openpipe-upload --data data/sft_warmup.jsonl --name "distressed-credit-v1"
```

### Debug / Smoke Test

```bash
# Tiny run to validate the pipeline
distressed-credit-train-grpo --config configs/debug.yaml
```

## Training Paths Comparison

| Path | Infra | Method | Quality |
|------|-------|--------|---------|
| **A: Online RL** (recommended) | GPU (1x A100 dev, 8x H100 prod) | GRPO with env interaction | Best — learns from reward signal |
| **B: OpenPipe managed SFT** | None (API) | RS-SFT only (not RL) | Baseline — learns format, not strategy |
| **C: Cleanup RS-SFT** | GPU | SFT on best RL trajectories | Cleanup — smooths RL artifacts |

## How Rewards Work

### Structured Verifier Stack (recommended)

Each step is scored by 8 independent verifiers. The total reward is:

```
total = sum(verifier_score * weight for each verifier)
```

Weights are configurable in `configs/verifier_weights.yaml`. To ablate a verifier, set its weight to 0.

### Legacy Terminal Reward (backward compatible)

```
reward = (recovery - baseline) * 100
       - 5 * rounds_elapsed
       + 10 if recovery > 50%
       + 20 if recovery > 65%
```

## Grouped Candidate Trajectories

For GRPO-style training, K candidate trajectories are generated per scenario seed:
- Same initial scenario, different model outputs (via sampling)
- Per-candidate verifier breakdown for comparison
- `num_generations` controls group size (default 8)
- Useful for policy gradient: higher reward = higher probability

## File Structure

```
distressed-credit-posttraining/
├── configs/
│   ├── sft.yaml               # Stage 1: SFT warmup
│   ├── grpo_multiturn.yaml     # Stage 2: Online RL (recommended default)
│   ├── grpo.yaml               # Stage 2: single-turn dev variant
│   ├── grpo_coreweave.yaml     # Stage 2: 8xH100 production
│   ├── debug.yaml              # Smoke test / pipeline validation
│   ├── cleanup_sft.yaml        # Stage 3: Cleanup RS-SFT
│   └── verifier_weights.yaml   # Verifier weight configuration
├── src/
│   ├── formatting.py           # Obs -> text prompt, text -> Action parsing
│   ├── verifiers.py            # Structured verifier reward stack
│   ├── rollout.py              # Episode generation + grouped trajectories
│   ├── reward.py               # Reward wrappers (verifier + legacy)
│   ├── sft_data.py             # Warmup data generation + rejection sampling
│   ├── train_sft.py            # Stage 1: SFT training (QLoRA)
│   ├── train_grpo.py           # Stage 2: Online RL (GRPO + verifiers)
│   ├── train_cleanup_sft.py    # Stage 3: Cleanup RS-SFT (NOT RL)
│   ├── evaluate.py             # Evaluation with verifier breakdowns
│   ├── preflight.py            # Local readiness checks
│   └── openpipe_upload.py      # Managed SFT upload (NOT RL)
├── distressed_credit_posttraining/  # Stable import namespace wrappers
├── pyproject.toml
└── README.md
```

## GRPO Training Details

### Conceptual Flow

1. Sample scenario seed
2. Reset environment
3. Render initial observation as prompt
4. Generate K candidate trajectories (grouped per scenario)
5. Score each with structured verifiers
6. Aggregate reward (weighted sum of verifier scores)
7. Update policy via GRPO (higher reward = higher probability)
8. Log traces and metrics

### DAPO-Style Improvements

- `beta=0.0`: No KL penalty — allows more exploration
- `scale_rewards=False`: Don't normalize rewards
- Converges ~2x faster than vanilla GRPO (arXiv:2503.14476)

### Budget Guidance (CoreWeave 8xH100 @ $25/hr)

| Tier | Hours | Cost | Config |
|------|-------|------|--------|
| Smoke test | 1 | $25 | debug.yaml |
| Minimum viable | 50 | $1,250 | grpo_multiturn.yaml |
| Good results | 100 | $2,500 | grpo_coreweave.yaml |

## SOTA References

- **DAPO** (arXiv:2503.14476): Decoupled clipping, no KL penalty. 50% faster convergence.
- **RC-GRPO** (arXiv:2602.03025): Reward-conditioned GRPO for multi-turn tool use.
- **LongRLVR** (arXiv:2603.02146): Dense verifiable rewards prevent vanishing gradients.
- **Practitioner's Guide** (arXiv:2510.01132, NeurIPS 2025): Dense step rewards + right SFT-to-RL ratio.

## What's NOT Implemented (and What It Would Take)

| Method | Status | Effort to Add |
|--------|--------|---------------|
| RLOO (grouped leave-one-out) | Interface ready via `num_generations` | Swap GRPO for RLOO trainer |
| GSPO | Interface ready | Swap trainer + add pairwise ranking |
| Online PRM (process reward model) | Verifier stack is the manual version | Train a learned step-level reward model |
| DPO | Not implemented — no preference pairs exist | Create preference pairs from grouped rollouts + train DPO |
| Full fine-tuning (no LoRA) | Not default | Remove `peft_config`, increase compute budget |
