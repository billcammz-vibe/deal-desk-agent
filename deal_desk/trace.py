"""Observability: every agent step, tool call, and token count, logged to a Trace
that is printed to the console as it happens and saved whole to traces/<run_id>.json."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

TRACES_DIR = Path(__file__).resolve().parent.parent / "traces"


@dataclass
class StepLog:
    agent: str  # "orchestrator" | "critic"
    kind: str  # "tool_call" | "message" | "decision"
    detail: str
    tool_name: Optional[str] = None
    tool_args: Optional[dict] = None
    tool_result_summary: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    timestamp: float = field(default_factory=time.time)


@dataclass
class Trace:
    run_id: str
    contract_name: str
    steps: list[StepLog] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None
    outcome: Optional[str] = None  # "success" | "approval_denied" | "error"

    @classmethod
    def start(cls, contract_name: str) -> "Trace":
        return cls(run_id=uuid.uuid4().hex[:12], contract_name=contract_name)

    def log(self, step: StepLog, *, console: bool = True) -> None:
        self.steps.append(step)
        if console:
            self._print_step(step)

    def _print_step(self, step: StepLog) -> None:
        prefix = f"[{step.agent:12s}]"
        if step.kind == "tool_call":
            args_str = json.dumps(step.tool_args, default=str) if step.tool_args else "{}"
            print(f"{prefix} tool_call  {step.tool_name}({args_str})")
            if step.tool_result_summary:
                print(f"{' ' * len(prefix)} -> {step.tool_result_summary}")
        else:
            print(f"{prefix} {step.kind:9s} {step.detail}")

    @property
    def total_input_tokens(self) -> int:
        return sum(s.input_tokens for s in self.steps)

    @property
    def total_output_tokens(self) -> int:
        return sum(s.output_tokens for s in self.steps)

    @property
    def tool_call_count(self) -> int:
        return sum(1 for s in self.steps if s.kind == "tool_call")

    def finish(self, outcome: str) -> None:
        self.outcome = outcome
        self.ended_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "contract_name": self.contract_name,
            "outcome": self.outcome,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_seconds": (self.ended_at - self.started_at) if self.ended_at else None,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "tool_call_count": self.tool_call_count,
            "steps": [asdict(s) for s in self.steps],
        }

    def save(self, directory: Path = TRACES_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.run_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path
