"""The orchestrator agent: a real reason -> tool-call -> observe loop over the
Anthropic tool-use API. The model decides which of the 5 tools to call and with
what arguments; nothing here hardcodes the sequence. A critic revision pass, if
requested, is injected as an extra user message and the loop runs again with the
same tools and the same shared RunState."""

from __future__ import annotations

from dataclasses import dataclass

from deal_desk.llm import create_message, orchestrator_model as default_orchestrator_model
from deal_desk.models import ALL_CLAUSE_TYPES, NegotiationBrief
from deal_desk.run_state import RunState
from deal_desk.tools import ORCHESTRATOR_TOOLS, execute_tool
from deal_desk.trace import StepLog, Trace

MAX_ITERATIONS = 20

_SYSTEM_PROMPT = f"""You are the orchestrator of a contract deal-desk. You are given a contract \
and must produce a validated negotiation brief by calling tools -- you decide the order and \
batching; nothing is scripted for you.

The 8 clause types you must cover: {", ".join(ct.value for ct in ALL_CLAUSE_TYPES)}.

Typical flow (not mandatory -- adapt if a tool call errors):
1. extract_clauses -- once, no arguments.
2. lookup_playbook_rule -- consult the standard position, batching clause types.
3. assess_risk -- batching clause types; this is deterministic, not your judgment call.
4. draft_redline -- only for clause types assess_risk flagged high or medium severity.
5. finalize_brief -- with a contract_name and a short summary. If it returns an ERROR, it \
tells you exactly what's missing; call the named tool again and retry finalize_brief.

Stop as soon as finalize_brief succeeds."""


class OrchestratorError(Exception):
    pass


@dataclass
class OrchestratorResult:
    brief: NegotiationBrief
    messages: list[dict]  # full message history, so a critic revision can continue it


def run_orchestrator(
    run_state: RunState,
    trace: Trace,
    *,
    model: str | None = None,
    max_iterations: int = MAX_ITERATIONS,
    resume_messages: list[dict] | None = None,
    revision_notes: list[str] | None = None,
) -> OrchestratorResult:
    model = model or default_orchestrator_model()
    messages: list[dict] = list(resume_messages) if resume_messages else [
        {
            "role": "user",
            "content": f"Produce a negotiation brief for the contract named {run_state.contract_name!r}.",
        }
    ]

    if revision_notes:
        notes_text = "\n".join(f"- {n}" for n in revision_notes)
        messages.append(
            {
                "role": "user",
                "content": (
                    "The critic reviewed your draft brief and requested one revision pass. "
                    f"Address these notes, then call finalize_brief again:\n{notes_text}"
                ),
            }
        )

    for iteration in range(1, max_iterations + 1):
        response = create_message(
            model=model,
            max_tokens=4096,
            system=_SYSTEM_PROMPT,
            messages=messages,
            tools=ORCHESTRATOR_TOOLS,
            tool_choice={"type": "auto"},
        )
        trace.log(
            StepLog(
                agent="orchestrator",
                kind="message",
                detail=f"iteration {iteration}, stop_reason={response.stop_reason}",
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )
        )

        assistant_content = [block.model_dump() for block in response.content]
        messages.append({"role": "assistant", "content": assistant_content})

        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        if not tool_use_blocks:
            if run_state.draft_brief is not None:
                break
            messages.append(
                {
                    "role": "user",
                    "content": "Continue -- call finalize_brief once you have everything it needs.",
                }
            )
            continue

        tool_results = []
        finalized_this_turn = False
        for block in tool_use_blocks:
            observation, is_error = execute_tool(block.name, block.input, run_state, trace)
            trace.log(
                StepLog(
                    agent="orchestrator",
                    kind="tool_call",
                    detail="",
                    tool_name=block.name,
                    tool_args=block.input,
                    tool_result_summary=observation[:300],
                )
            )
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": observation,
                    "is_error": is_error,
                }
            )
            if block.name == "finalize_brief" and not is_error:
                finalized_this_turn = True

        messages.append({"role": "user", "content": tool_results})

        if finalized_this_turn and run_state.draft_brief is not None:
            break
    else:
        raise OrchestratorError(f"hit max_iterations={max_iterations} without a finalized brief")

    if run_state.draft_brief is None:
        raise OrchestratorError("orchestrator loop ended without a finalized brief")

    return OrchestratorResult(brief=run_state.draft_brief, messages=messages)  # type: ignore[arg-type]
