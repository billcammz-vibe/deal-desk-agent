"""The critic agent: a second, independent model call that reviews the orchestrator's
draft brief against the playbook and the original contract, and can send it back for
exactly one revision pass. This is the multi-agent collaboration -- a separate agent
with its own system prompt and its own judgment, not a second pass of the same prompt."""

from __future__ import annotations

from dataclasses import dataclass

from deal_desk.llm import forced_tool_call, orchestrator_model as default_critic_model
from deal_desk.models import NegotiationBrief
from deal_desk.run_state import RunState
from deal_desk.trace import StepLog, Trace

SUBMIT_REVIEW_TOOL = {
    "name": "submit_review",
    "description": "Submit the critic's verdict on the draft negotiation brief.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["approve", "revise"]},
            "notes": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Specific, actionable notes if verdict is 'revise'. Empty if approved.",
            },
        },
        "required": ["verdict", "notes"],
    },
}

_SYSTEM_PROMPT = """You are the critic in a contract deal-desk. You did not write the draft \
brief -- the orchestrator agent did. Your job is to check its work against the playbook and \
the original contract, independently, and catch anything it got wrong:

- A clause marked found=false that is actually present in the contract text (or vice versa).
- A risk severity that doesn't match the playbook's severity_if_missing/severity_if_deviates.
- A high/medium risk with no redline, or a redline that doesn't actually fix the flagged gap.
- A summary that misrepresents the deal's biggest risks.

Call submit_review with verdict "approve" if the brief is sound, or "revise" with specific, \
actionable notes (quote the clause type) if not. You get exactly one revision pass -- make \
your notes count."""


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
    user_message = (
        f"ORIGINAL CONTRACT:\n\n{run_state.contract_text}\n\n"
        f"DRAFT BRIEF (JSON):\n\n{brief.model_dump_json(indent=2)}"
    )
    tool_input, response = forced_tool_call(
        model=model,
        system=_SYSTEM_PROMPT,
        user_message=user_message,
        tool=SUBMIT_REVIEW_TOOL,
        max_tokens=2048,
    )
    verdict = tool_input["verdict"]
    notes = tool_input.get("notes", [])

    trace.log(
        StepLog(
            agent="critic",
            kind="decision",
            detail=f"verdict={verdict} notes={len(notes)}",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
    )

    return CriticVerdict(approved=(verdict == "approve"), notes=notes)
