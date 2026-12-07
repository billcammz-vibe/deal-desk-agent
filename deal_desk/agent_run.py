"""The orchestrator -> critic -> (optional) one revision pass sequence, shared by
pipeline.py (which adds the approval gate + export) and eval/run_eval.py (which
instead scores the result against gold labels). Kept in one place so neither
caller re-implements the critic's one-revision cap."""

from __future__ import annotations

from dataclasses import dataclass

from deal_desk.critic import CriticVerdict, run_critic
from deal_desk.models import NegotiationBrief
from deal_desk.orchestrator import run_orchestrator
from deal_desk.run_state import RunState
from deal_desk.trace import Trace


@dataclass
class AgentRunResult:
    brief: NegotiationBrief
    critic_history: list[CriticVerdict]


def run_agent(
    run_state: RunState,
    trace: Trace,
    *,
    orchestrator_model: str | None = None,
    critic_model: str | None = None,
) -> AgentRunResult:
    result = run_orchestrator(run_state, trace, model=orchestrator_model)
    verdict = run_critic(run_state, result.brief, trace, model=critic_model)
    critic_history = [verdict]

    if verdict.approved:
        return AgentRunResult(brief=result.brief, critic_history=critic_history)

    revised = run_orchestrator(
        run_state,
        trace,
        model=orchestrator_model,
        resume_messages=result.messages,
        revision_notes=verdict.notes,
    )
    second_verdict = run_critic(run_state, revised.brief, trace, model=critic_model)
    critic_history.append(second_verdict)
    return AgentRunResult(brief=revised.brief, critic_history=critic_history)
