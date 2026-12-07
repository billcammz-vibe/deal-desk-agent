"""Wires the shared agent run (orchestrator -> critic -> optional revision, see
agent_run.py) to the approval gate and the export step. This is the one place
that knows a *run* ends with writing a file -- the eval harness reuses run_agent
directly and never exports anything."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from deal_desk.agent_run import run_agent
from deal_desk.critic import CriticVerdict
from deal_desk.guardrails import ApprovalCallback, ApprovalDenied, ApprovalRequest, require_approval
from deal_desk.models import NegotiationBrief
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

    try:
        agent_result = run_agent(
            run_state, trace, orchestrator_model=orchestrator_model, critic_model=critic_model
        )

        require_approval(
            approval_callback,
            ApprovalRequest(
                action="export_brief",
                description=f"Write the negotiation brief for {contract_name!r} to disk.",
                payload={"contract_name": contract_name},
            ),
        )
        exported_path = _export(agent_result.brief, trace.run_id, export_dir)

        trace.finish("success")
        return PipelineResult(
            brief=agent_result.brief,
            trace=trace,
            critic_history=agent_result.critic_history,
            exported_path=exported_path,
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
