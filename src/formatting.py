"""Convert environment observations and actions to/from text for LLM training.

The LLM sees a text prompt describing the negotiation state and must output
a structured JSON action. This module handles both directions.
"""
# ruff: noqa: E402

from __future__ import annotations

import json
from typing import Optional

from ._deps import ensure_distressed_credit_env_importable

ensure_distressed_credit_env_importable()

from distressed_credit_env.models import NegotiationAction, NegotiationObservation

SYSTEM_PROMPT = """\
You are the Ad Hoc Committee of Senior Unsecured Noteholders in a Chapter 11 \
restructuring negotiation. Your goal is to maximize recovery for your \
constituency — the holders of senior unsecured notes.

You negotiate with the debtor over a Plan of Reorganization. Each round you \
choose one action. Respond with a JSON object containing your action.

Available actions:
- ACCEPT_PLAN: Accept the debtor's current plan.
- REJECT_PLAN: Reject without counter-proposal. Debtor may improve slightly.
- COUNTER_PROPOSAL: Submit specific terms. Include "counter_proposal" with keys:
    unsecured_cash_ask (float $M), unsecured_equity_ask (float 0-1),
    junior_cash_ask (float $M), equity_wipeout (0 or 1).
- FILE_OBJECTION: File formal court objection. Include "objection_basis":
    one of "unfair_discrimination", "not_fair_and_equitable", "bad_faith".
- REQUEST_INFORMATION: Request data. Include "information_request":
    one of "liquidation_analysis", "management_projections", "comparable_transactions".
- SEEK_ALTERNATIVE_PLAN: Attempt to file a competing plan (only works after exclusivity expires).
"""


def observation_to_prompt(obs: NegotiationObservation) -> str:
    """Convert an observation into a user-turn prompt for the LLM."""
    lines = [
        f"Round {obs.round_number}/10 | Day {obs.days_in_bankruptcy} in bankruptcy",
        f"Exclusivity: {'Active' if obs.exclusivity_remaining else 'Expired'}",
        f"Court hearing: {'Scheduled' if obs.court_hearing_scheduled else 'None'}",
        f"Secured lender stance: {obs.secured_lender_stance}",
        "",
        "=== Capital Structure ===",
        f"  Secured debt:     ${obs.secured_face_value:.1f}M",
        f"  Unsecured notes:  ${obs.unsecured_face_value:.1f}M",
        f"  Junior claims:    ${obs.junior_claims:.1f}M",
        "",
        "=== Financials ===",
        f"  Revenue:            ${obs.revenue:.1f}M",
        f"  EBITDA:             ${obs.ebitda:.1f}M",
        f"  Reorganization EV:  ${obs.reorganization_value:.1f}M",
        f"  Liquidation value:  ${obs.liquidation_value:.1f}M",
        "",
        "=== Current Debtor Plan ===",
        f"  Unsecured cash:     ${obs.debtor_plan_unsecured_cash:.1f}M",
        f"  Unsecured equity:   {obs.debtor_plan_unsecured_equity_pct:.1%}",
        f"  Junior cash:        ${obs.debtor_plan_junior_cash:.1f}M",
        f"  Equity retention:   {obs.debtor_plan_equity_retention:.1%}",
        "",
        f"  => Implied unsecured recovery: {obs.implied_unsecured_recovery:.1%}",
        f"  => Implied junior recovery:    {obs.implied_junior_recovery:.1%}",
        "",
        "What is your action? Respond with a JSON object.",
    ]
    return "\n".join(lines)


def action_to_text(action: NegotiationAction) -> str:
    """Serialize an action to JSON text (the expected model output format)."""
    d = {"action_type": action.action_type}
    if action.counter_proposal is not None:
        d["counter_proposal"] = action.counter_proposal
    if action.objection_basis is not None:
        d["objection_basis"] = action.objection_basis
    if action.information_request is not None:
        d["information_request"] = action.information_request
    return json.dumps(d)


def parse_action_from_text(text: str) -> Optional[NegotiationAction]:
    """Parse a model's text output into a NegotiationAction.

    Extracts the first JSON object found in the text. Returns None if parsing fails.
    """
    # Find first { ... } block
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    end = start
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    try:
        d = json.loads(text[start:end])
        # Only keep fields that NegotiationAction accepts — LLMs often add
        # extra keys like "reasoning" which would cause a ValidationError.
        allowed = {"action_type", "counter_proposal", "objection_basis", "information_request"}
        d = {k: v for k, v in d.items() if k in allowed}
        return NegotiationAction(**d)
    except (json.JSONDecodeError, Exception):
        return None


def build_chat_messages(
    obs: NegotiationObservation,
) -> list[dict[str, str]]:
    """Build a chat-format message list for a single turn."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": observation_to_prompt(obs)},
    ]
