"""Preflight checks for local post-training readiness.

This verifies:
- core env imports and one reset/step interaction
- optional RL dependency availability
- CUDA visibility for training
- TRL environment_factory compatibility for multi-turn mode
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
from dataclasses import dataclass
from typing import Any

from ._deps import ensure_distressed_credit_env_importable

ensure_distressed_credit_env_importable()


@dataclass
class CheckResult:
    name: str
    passed: bool
    details: str
    severity: str = "error"  # error | warning | info


def _check_core_environment() -> list[CheckResult]:
    from distressed_credit_env.server.environment import DistressedCreditEnv

    from .formatting import parse_action_from_text

    results: list[CheckResult] = []
    env = DistressedCreditEnv()
    obs = env.reset(seed=42)

    results.append(
        CheckResult(
            name="env_reset",
            passed=obs.round_number == 1 and not obs.done,
            details=f"round={obs.round_number}, done={obs.done}",
        )
    )

    action = parse_action_from_text('{"action_type":"REJECT_PLAN"}')
    if action is None:
        results.append(
            CheckResult(
                name="action_parse",
                passed=False,
                details="Could not parse canonical action JSON.",
            )
        )
        return results

    next_obs = env.step(action)
    results.append(
        CheckResult(
            name="env_step",
            passed=next_obs.round_number >= 2,
            details=f"next_round={next_obs.round_number}, done={next_obs.done}",
        )
    )
    return results


def _import_optional_module(name: str) -> tuple[bool, str, Any]:
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError:
        return False, "not installed", None
    version = getattr(mod, "__version__", "unknown")
    return True, f"version={version}", mod


def _check_training_stack() -> list[CheckResult]:
    module_names = ["torch", "transformers", "trl", "datasets", "peft", "accelerate"]
    results: list[CheckResult] = []
    loaded: dict[str, Any] = {}

    for module_name in module_names:
        ok, details, module = _import_optional_module(module_name)
        if module is not None:
            loaded[module_name] = module
        results.append(
            CheckResult(
                name=f"dep_{module_name}",
                passed=ok,
                details=details,
                severity="warning",
            )
        )

    torch_mod = loaded.get("torch")
    if torch_mod is not None:
        cuda_ok = bool(torch_mod.cuda.is_available())
        details = "CUDA detected" if cuda_ok else "CUDA not detected"
        results.append(
            CheckResult(
                name="torch_cuda",
                passed=cuda_ok,
                details=details,
                severity="warning",
            )
        )

    trl_mod = loaded.get("trl")
    if trl_mod is not None and hasattr(trl_mod, "GRPOTrainer"):
        supports_env_factory = "environment_factory" in inspect.signature(
            trl_mod.GRPOTrainer.__init__
        ).parameters
        details = (
            "GRPOTrainer supports environment_factory"
            if supports_env_factory
            else "GRPOTrainer lacks environment_factory; multi-turn mode unavailable"
        )
        results.append(
            CheckResult(
                name="trl_environment_factory",
                passed=supports_env_factory,
                details=details,
                severity="warning",
            )
        )

    return results


def _print_human_report(results: list[CheckResult]) -> None:
    for result in results:
        marker = "PASS" if result.passed else "FAIL"
        print(f"[{marker}] {result.name}: {result.details}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Distressed credit post-training preflight")
    parser.add_argument(
        "--require-train",
        action="store_true",
        help="Fail if optional RL training dependencies are missing or unsupported.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON report.",
    )
    args = parser.parse_args()

    results = _check_core_environment() + _check_training_stack()

    if args.json:
        print(
            json.dumps(
                [
                    {
                        "name": r.name,
                        "passed": r.passed,
                        "details": r.details,
                        "severity": r.severity,
                    }
                    for r in results
                ],
                indent=2,
            )
        )
    else:
        _print_human_report(results)

    hard_failures = [r for r in results if not r.passed and r.severity == "error"]
    train_warnings = [r for r in results if not r.passed and r.severity == "warning"]

    if hard_failures:
        raise SystemExit(1)
    if args.require_train and train_warnings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
