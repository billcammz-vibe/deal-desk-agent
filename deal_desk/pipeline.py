"""Wires the orchestrator, the critic's single revision pass, the approval gate,
and the export step into one run. This is the one place that knows the overall
shape of a run -- everything it calls is itself agentic or deterministic, never
a second copy of the sequencing logic."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from deal_desk.critic import CriticVerdict, run_critic
from deal_desk.guardrails import ApprovalCallback, ApprovalDenied, ApprovalRequest, require_approval
from deal_desk.models import NegotiationBrief
from deal_desk.orchestrator import run_orchestrator
from deal_desk.run_state import RunState
from deal_desk.trace import Trace

BRIEFS_DIR = Path(__file__).resolve().parent.parent / "briefs"


@dataclass
class PipelineResult:
    brief: NegotiationBrief
    trace: Trace
    critic_history: list[CriticVerdict]
    exported_path: Optional[Path]


def run_pipeline(
    contract_text: str,
    contract_name: str,
    *,
    approval_callback: ApprovalCallback,
    export_dir: Path = BRIEFS_DIR,
    orchestrator_model: str | None = None,
    critic_model: str | None = None,
) -> PipelineResult:
    trace = Trace.start(contract_name)
    run_state = RunState(contract_text=contract_text, contract_name=contract_name)
    critic_history: list[CriticVerdict] = []

    try:
        result = run_orchestrator(run_state, trace, model=orchestrator_model)
        verdict = run_critic(run_state, result.brief, trace, model=critic_model)
        critic_history.append(verdict)

        if not verdict.approved:
            revised = run_orchestrator(
                run_state,
                trace,
                model=orchestrator_model,
                resume_messages=result.messages,
                revision_notes=verdict.notes,
            )
            second_verdict = run_critic(run_state, revised.brief, trace, model=critic_model)
            critic_history.append(second_verdict)
            final_brief = revised.brief
        else:
            final_brief = result.brief

        require_approval(
            approval_callback,
            ApprovalRequest(
                action="export_brief",
                description=f"Write the negotiation brief for {contract_name!r} to disk.",
                payload={"contract_name": contract_name},
            ),
        )
        exported_path = _export(final_brief, trace.run_id, export_dir)

        trace.finish("success")
        return PipelineResult(
            brief=final_brief, trace=trace, critic_history=critic_history, exported_path=exported_path
        )

    except ApprovalDenied:
        trace.finish("approval_denied")
        raise
    except Exception:
        trace.finish("error")
        raise
    finally:
        trace.save()


def _export(brief: NegotiationBrief, run_id: str, export_dir: Path) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    path = export_dir / f"{run_id}.json"
    path.write_text(json.dumps(brief.model_dump(mode="json"), indent=2))
    return path
