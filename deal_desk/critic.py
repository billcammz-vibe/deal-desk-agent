"""The critic agent: a second, independent model call that reviews the orchestrator's
draft brief against the playbook and the original contract, and can send it back for
exactly one revision pass. This is the multi-agent collaboration -- a separate agent
with its own system prompt and its own judgment, not a second pass of the same prompt."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import ValidationError

from deal_desk.llm import forced_tool_call, orchestrator_model as default_critic_model
from deal_desk.models import CriticReview, NegotiationBrief
from deal_desk.playbook import load_playbook
from deal_desk.run_state import RunState
from deal_desk.trace import StepLog, Trace

SUBMIT_REVIEW_TOOL = {
    "name": "submit_review",
    "description": "Submit the result of each check on the draft negotiation brief.",
    "input_schema": {
        "type": "object",
        "properties": {
            "checks": {
                "type": "array",
                "description": "One entry per clause type, one for the redlines and one for the summary.",
                "items": {
                    "type": "object",
                    "properties": {
                        "item": {"type": "string", "description": "What was checked, e.g. liability_cap."},
                        "finding": {
                            "type": "string",
                            "description": (
                                "One sentence. For an error: what the brief says, and the contract "
                                "text or playbook rule that proves it wrong."
                            ),
                        },
                        "is_error": {
                            "type": "boolean",
                            "description": "True only if the brief must change.",
                        },
                    },
                    "required": ["item", "finding", "is_error"],
                },
            },
        },
        "required": ["checks"],
    },
}

_SYSTEM_PROMPT = """You are the critic in a contract deal-desk. You did not write the draft \
brief -- the orchestrator agent did. Your job is to check its work against the playbook and \
the original contract, independently, and catch anything it got wrong:

- A clause marked found=false that is actually present in the contract text (or vice versa), \
or an extracted number, party or jurisdiction that differs from the contract.
- A risk severity that doesn't match its rule: severity_if_missing when the clause is absent, \
severity_if_deviates when it is present but breaks the rule. Termination has two rules: if the \
contract has a termination clause but lacks a cure period or a convenience right, that rule \
counts as deviating, not missing.
- A high/medium risk with no redline, or a redline that doesn't actually fix the flagged gap.
- A summary that misrepresents the deal's biggest risks.

These are correct by design, so don't report them:
- A clause that meets its rule has no risk entry.
- A low risk has no redline.
- A redline for a missing clause has no original_text.
- Facts the contract doesn't state are null.

Set is_error=true only for something you can prove wrong from the contract or the playbook. \
Wording you would have chosen differently is not an error. Any error sends the brief back, and \
you get exactly one revision pass -- make each error specific and actionable."""


@dataclass
class CriticVerdict:
    approved: bool
    notes: list[str]


def run_critic(
    run_state: RunState,
    brief: NegotiationBrief,
    trace: Trace,
    *,
    model: str | None = None,
) -> CriticVerdict:
    model = model or default_critic_model()
    rules = "\n".join(r.model_dump_json(exclude_none=True) for r in load_playbook().rules)
    user_message = (
        f"PLAYBOOK RULES (one JSON object per line):\n\n{rules}\n\n"
        f"ORIGINAL CONTRACT:\n\n{run_state.contract_text}\n\n"
        f"DRAFT BRIEF (JSON):\n\n{brief.model_dump_json(indent=2)}"
    )

    def _call(message: str) -> dict:
        tool_input, response = forced_tool_call(
            model=model,
            system=_SYSTEM_PROMPT,
            user_message=message,
            tool=SUBMIT_REVIEW_TOOL,
            max_tokens=2048,
        )
        trace.log(
            StepLog(
                agent="critic",
                kind="message",
                detail=f"model={model}",
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
            console=False,
        )
        return tool_input

    try:
        review = CriticReview.model_validate(_call(user_message))
    except ValidationError as exc:
        review = CriticReview.model_validate(  # raises if still bad
            _call(f"{user_message}\n\nYour previous submission was invalid:\n{exc}\nResubmit the full review.")
        )

    # The code decides the verdict, so a review that finds no errors can't still ask for a revision.
    notes = [f"{c.item}: {c.finding}" for c in review.checks if c.is_error]
    trace.log(
        StepLog(
            agent="critic",
            kind="decision",
            detail=f"verdict={'revise' if notes else 'approve'} notes={notes}",
        )
    )
    return CriticVerdict(approved=not notes, notes=notes)
