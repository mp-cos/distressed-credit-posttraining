"""Structured verifier reward stack.

Decomposes reward computation into named, auditable verifier components.
Each verifier returns a score and optional metadata. The final reward is
an explicit weighted combination defined in config, not hardcoded.

Verifiers:
    format_verifier:    Does the output contain valid JSON?
    parser_verifier:    Can the JSON be parsed into a NegotiationAction?
    legality_verifier:  Is the action legal in the current env state?
    tool_use_verifier:  Does the action use required fields correctly?
    progress_verifier:  Does the step improve recovery?
    terminal_verifier:  Final episode outcome quality.
    efficiency_verifier: Penalizes wasted turns / excessive rounds.
    constraint_verifier: Hard constraint checks (e.g., objection limits).
"""

# ruff: noqa: E402

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from ._deps import ensure_distressed_credit_env_importable

ensure_distressed_credit_env_importable()

from distressed_credit_env.models import NegotiationAction, NegotiationObservation
from distressed_credit_env.server.environment import DistressedCreditEnv

from .formatting import parse_action_from_text


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class VerifierScore:
    """Result from a single verifier."""
    name: str
    score: float
    passed: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RewardBreakdown:
    """Full verifier breakdown for one step or episode."""
    scores: dict[str, VerifierScore] = field(default_factory=dict)
    total: float = 0.0
    weights_used: dict[str, float] = field(default_factory=dict)
    step_taken: bool = False
    obs: Optional[NegotiationObservation] = None
    action: Optional[NegotiationAction] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "step_taken": self.step_taken,
            "components": {
                name: {"score": vs.score, "passed": vs.passed, "metadata": vs.metadata}
                for name, vs in self.scores.items()
            },
            "weights": self.weights_used,
        }


# ---------------------------------------------------------------------------
# Default verifier weights
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS: dict[str, float] = {
    "format": 1.0,
    "parser": 1.0,
    "legality": 1.0,
    "tool_use": 0.5,
    "progress": 1.0,
    "terminal": 1.0,
    "efficiency": 0.3,
    "constraint": 1.0,
}


# ---------------------------------------------------------------------------
# Individual verifiers
# ---------------------------------------------------------------------------

def format_verifier(completion: str) -> VerifierScore:
    """Check whether the model output contains a JSON object."""
    start = completion.find("{")
    if start == -1:
        return VerifierScore(name="format", score=-5.0, passed=False,
                             metadata={"reason": "no_json_object_found"})

    depth = 0
    for i in range(start, len(completion)):
        if completion[i] == "{":
            depth += 1
        elif completion[i] == "}":
            depth -= 1
            if depth == 0:
                json_str = completion[start:i + 1]
                try:
                    json.loads(json_str)
                    return VerifierScore(name="format", score=1.0, passed=True)
                except json.JSONDecodeError:
                    return VerifierScore(name="format", score=-3.0, passed=False,
                                        metadata={"reason": "invalid_json"})

    return VerifierScore(name="format", score=-5.0, passed=False,
                         metadata={"reason": "unclosed_json"})


def parser_verifier(completion: str) -> tuple[VerifierScore, Optional[NegotiationAction]]:
    """Check whether the output can be parsed into a valid NegotiationAction."""
    action = parse_action_from_text(completion)
    if action is None:
        return (
            VerifierScore(name="parser", score=-10.0, passed=False,
                          metadata={"reason": "parse_failed"}),
            None,
        )
    return (
        VerifierScore(name="parser", score=2.0, passed=True,
                      metadata={"action_type": action.action_type}),
        action,
    )


def legality_verifier(
    action: NegotiationAction,
    env: DistressedCreditEnv,
) -> VerifierScore:
    """Check whether the action is legal in the current env state."""
    if not env.is_initialized:
        return VerifierScore(name="legality", score=-5.0, passed=False,
                             metadata={"reason": "env_not_initialized"})

    # SEEK_ALTERNATIVE_PLAN only works after exclusivity expires
    if action.action_type == "SEEK_ALTERNATIVE_PLAN" and env.exclusivity_remaining:
        return VerifierScore(name="legality", score=-2.0, passed=False,
                             metadata={"reason": "exclusivity_active"})

    # FILE_OBJECTION beyond max has no effect
    if action.action_type == "FILE_OBJECTION" and env.objections_used >= env.max_objections:
        return VerifierScore(name="legality", score=-1.0, passed=False,
                             metadata={"reason": "objections_exhausted"})

    # COUNTER_PROPOSAL should have counter_proposal data
    if action.action_type == "COUNTER_PROPOSAL" and not action.counter_proposal:
        return VerifierScore(name="legality", score=-1.0, passed=False,
                             metadata={"reason": "missing_counter_proposal_data"})

    return VerifierScore(name="legality", score=1.0, passed=True)


def tool_use_verifier(action: NegotiationAction) -> VerifierScore:
    """Check whether required tool fields are correctly provided."""
    if action.action_type == "COUNTER_PROPOSAL":
        cp = action.counter_proposal or {}
        required_keys = {"unsecured_cash_ask", "unsecured_equity_ask"}
        present = required_keys & set(cp.keys())
        if present == required_keys:
            return VerifierScore(name="tool_use", score=2.0, passed=True)
        return VerifierScore(name="tool_use", score=-1.0, passed=False,
                             metadata={"missing_keys": list(required_keys - present)})

    if action.action_type == "FILE_OBJECTION":
        valid_bases = {"unfair_discrimination", "not_fair_and_equitable", "bad_faith"}
        if action.objection_basis in valid_bases:
            return VerifierScore(name="tool_use", score=1.0, passed=True)
        return VerifierScore(name="tool_use", score=-0.5, passed=False,
                             metadata={"reason": "invalid_objection_basis"})

    if action.action_type == "REQUEST_INFORMATION":
        valid_requests = {"liquidation_analysis", "management_projections", "comparable_transactions"}
        if action.information_request in valid_requests:
            return VerifierScore(name="tool_use", score=1.0, passed=True)
        return VerifierScore(name="tool_use", score=-0.5, passed=False,
                             metadata={"reason": "invalid_information_request"})

    # Simple actions (ACCEPT_PLAN, REJECT_PLAN, SEEK_ALTERNATIVE_PLAN) need no extra fields
    return VerifierScore(name="tool_use", score=0.5, passed=True)


def progress_verifier(
    recovery_before: float,
    recovery_after: float,
    done: bool,
) -> VerifierScore:
    """Measure whether the step improved the episode state."""
    delta = recovery_after - recovery_before
    if done:
        # Terminal step — progress is captured by terminal_verifier
        return VerifierScore(name="progress", score=0.0, passed=True,
                             metadata={"terminal": True})

    if delta > 0.05:
        return VerifierScore(name="progress", score=delta * 30.0, passed=True,
                             metadata={"recovery_delta": round(delta, 4)})
    elif delta > 0:
        return VerifierScore(name="progress", score=delta * 20.0, passed=True,
                             metadata={"recovery_delta": round(delta, 4)})
    else:
        return VerifierScore(name="progress", score=max(delta * 10.0, -2.0), passed=False,
                             metadata={"recovery_delta": round(delta, 4)})


def terminal_verifier(
    obs: NegotiationObservation,
    env: DistressedCreditEnv,
) -> VerifierScore:
    """Score the final episode outcome. Only meaningful when obs.done is True."""
    if not obs.done:
        return VerifierScore(name="terminal", score=0.0, passed=True,
                             metadata={"reason": "not_terminal"})

    state = env.state
    recovery = state.final_recovery_rate or 0.0
    outcome = state.outcome or "UNKNOWN"

    baseline = env.baseline_recovery
    recovery_over_baseline = recovery - baseline
    score = recovery_over_baseline * 100.0

    # Bonus tiers
    if recovery > 0.50:
        score += 10.0
    if recovery > 0.65:
        score += 20.0

    return VerifierScore(
        name="terminal",
        score=round(score, 2),
        passed=outcome == "CONFIRMED",
        metadata={
            "outcome": outcome,
            "recovery": round(recovery, 4),
            "baseline": round(baseline, 4),
            "recovery_over_baseline": round(recovery_over_baseline, 4),
        },
    )


def efficiency_verifier(
    round_number: int,
    max_rounds: int = 10,
    penalty_per_round: float = 0.5,
) -> VerifierScore:
    """Lightly penalize excessive turns."""
    penalty = -penalty_per_round * round_number
    return VerifierScore(
        name="efficiency",
        score=round(penalty, 2),
        passed=round_number <= max_rounds,
        metadata={"rounds_used": round_number, "max_rounds": max_rounds},
    )


def constraint_verifier(
    action: NegotiationAction,
    obs: NegotiationObservation,
) -> VerifierScore:
    """Check hard constraints and forbidden actions."""
    # Don't accept terrible deals
    if action.action_type == "ACCEPT_PLAN" and obs.implied_unsecured_recovery < 0.25:
        return VerifierScore(name="constraint", score=-20.0, passed=False,
                             metadata={"reason": "accepted_low_recovery",
                                       "recovery": round(obs.implied_unsecured_recovery, 4)})

    return VerifierScore(name="constraint", score=0.0, passed=True)


# ---------------------------------------------------------------------------
# Composite scoring
# ---------------------------------------------------------------------------

def score_step_with_verifiers(
    completion: str,
    env: DistressedCreditEnv,
    weights: Optional[dict[str, float]] = None,
    recovery_before: Optional[float] = None,
) -> RewardBreakdown:
    """Score a single step using the full verifier stack.

    Executes env.step() if the action parses successfully.

    Args:
        completion: Raw model output text.
        env: Environment in current state (step will be executed if action parses).
        weights: Per-verifier weights. Uses DEFAULT_WEIGHTS if None.
        recovery_before: Recovery rate before this step (for progress verifier).

    Returns:
        RewardBreakdown with per-verifier scores, weighted total, and metadata:
        - step_taken: True if env.step() was called
        - obs: The observation returned by env.step() (None if step not taken)
        - action: The parsed action (None if parse failed)
    """
    w = weights or DEFAULT_WEIGHTS
    breakdown = RewardBreakdown(weights_used=dict(w))

    # 1. Format check
    fmt = format_verifier(completion)
    breakdown.scores["format"] = fmt
    if not fmt.passed:
        # Early exit — can't proceed without valid JSON
        breakdown.total = fmt.score * w.get("format", 1.0)
        return breakdown

    # 2. Parse check
    parse_result, action = parser_verifier(completion)
    breakdown.scores["parser"] = parse_result
    if action is None:
        breakdown.total = (
            fmt.score * w.get("format", 1.0)
            + parse_result.score * w.get("parser", 1.0)
        )
        return breakdown

    breakdown.action = action

    # 3. Legality check (pre-step, reads env state)
    legality = legality_verifier(action, env)
    breakdown.scores["legality"] = legality

    # 4. Tool use check (stateless)
    tool = tool_use_verifier(action)
    breakdown.scores["tool_use"] = tool

    # Get recovery before step if not provided
    if recovery_before is None:
        recovery_before = env.current_unsecured_recovery

    # 5. Execute the step
    obs = env.step(action)
    breakdown.step_taken = True
    breakdown.obs = obs

    recovery_after = env.current_unsecured_recovery

    # 6. Progress check
    progress = progress_verifier(recovery_before, recovery_after, obs.done)
    breakdown.scores["progress"] = progress

    # 7. Terminal check
    terminal = terminal_verifier(obs, env)
    breakdown.scores["terminal"] = terminal

    # 8. Efficiency
    eff = efficiency_verifier(env.current_round)
    breakdown.scores["efficiency"] = eff

    # 9. Constraint check
    constraint = constraint_verifier(action, obs)
    breakdown.scores["constraint"] = constraint

    # Weighted total
    breakdown.total = sum(
        vs.score * w.get(name, 0.0)
        for name, vs in breakdown.scores.items()
    )
    breakdown.total = round(breakdown.total, 4)

    return breakdown


def score_completion_without_stepping(
    completion: str,
    env: DistressedCreditEnv,
    weights: Optional[dict[str, float]] = None,
) -> RewardBreakdown:
    """Score a completion's format/parser/legality/tool_use WITHOUT stepping the env.

    Useful for multi-turn wrappers that manage their own stepping.

    Returns:
        RewardBreakdown with pre-step verifier scores only.
        step_taken is always False. action is set if parse succeeded.
    """
    w = weights or DEFAULT_WEIGHTS
    breakdown = RewardBreakdown(weights_used=dict(w))

    fmt = format_verifier(completion)
    breakdown.scores["format"] = fmt
    if not fmt.passed:
        breakdown.total = fmt.score * w.get("format", 1.0)
        return breakdown

    parse_result, action = parser_verifier(completion)
    breakdown.scores["parser"] = parse_result
    if action is None:
        breakdown.total = (
            fmt.score * w.get("format", 1.0)
            + parse_result.score * w.get("parser", 1.0)
        )
        return breakdown

    breakdown.action = action

    legality = legality_verifier(action, env)
    breakdown.scores["legality"] = legality

    tool = tool_use_verifier(action)
    breakdown.scores["tool_use"] = tool

    breakdown.total = sum(
        vs.score * w.get(name, 0.0)
        for name, vs in breakdown.scores.items()
    )
    breakdown.total = round(breakdown.total, 4)

    return breakdown


def score_episode_with_verifiers(
    completions: list[str],
    seed: int,
    weights: Optional[dict[str, float]] = None,
) -> tuple[RewardBreakdown, list[RewardBreakdown]]:
    """Score a full episode with per-step verifier breakdowns.

    Returns:
        (episode_summary, per_step_breakdowns)
        episode_summary aggregates all verifier scores across steps.
        per_step_breakdowns has one RewardBreakdown per step.
    """
    env = DistressedCreditEnv()
    env.reset(seed=seed)
    w = weights or DEFAULT_WEIGHTS

    step_breakdowns: list[RewardBreakdown] = []
    recovery_before = env.current_unsecured_recovery

    for completion in completions:
        bd = score_step_with_verifiers(completion, env, weights=w, recovery_before=recovery_before)
        step_breakdowns.append(bd)

        if bd.step_taken:
            recovery_before = env.current_unsecured_recovery
        if env.is_done:
            break

    # Episode-level summary
    episode_summary = RewardBreakdown(weights_used=dict(w))
    total = sum(bd.total for bd in step_breakdowns)
    episode_summary.total = round(total, 4)

    # Aggregate pass rates per verifier
    for name in w:
        relevant = [bd.scores[name] for bd in step_breakdowns if name in bd.scores]
        if relevant:
            avg_score = sum(vs.score for vs in relevant) / len(relevant)
            pass_rate = sum(1 for vs in relevant if vs.passed) / len(relevant)
            episode_summary.scores[name] = VerifierScore(
                name=name,
                score=round(avg_score, 4),
                passed=pass_rate > 0.5,
                metadata={"pass_rate": round(pass_rate, 4), "n_steps": len(relevant)},
            )

    return episode_summary, step_breakdowns
