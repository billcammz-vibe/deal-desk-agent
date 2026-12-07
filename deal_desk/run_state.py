"""The shared run-state: contextual memory carried across every step of a run.

Tools read and write here instead of round-tripping large payloads through the
model's context window -- e.g. extract_clauses stores full Clause objects here and
hands the model back only a compact summary, so later tool calls (assess_risk,
draft_redline) can look a clause up by clause_type without the model re-stating it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from deal_desk.models import Clause, ClauseType, PlaybookVerdict, Redline, RiskFlag


@dataclass
class RunState:
    contract_text: str
    contract_name: str
    clauses: dict[ClauseType, Clause] = field(default_factory=dict)
    risks: dict[ClauseType, list[RiskFlag]] = field(default_factory=dict)
    verdicts: dict[ClauseType, list[PlaybookVerdict]] = field(default_factory=dict)
    redlines: dict[ClauseType, Redline] = field(default_factory=dict)
    draft_brief: object | None = None  # set by finalize_brief; NegotiationBrief at runtime
    critic_notes: list[str] = field(default_factory=list)

    def extracted_types(self) -> set[ClauseType]:
        return set(self.clauses.keys())

    def missing_types(self) -> set[ClauseType]:
        from deal_desk.models import ALL_CLAUSE_TYPES

        return set(ALL_CLAUSE_TYPES) - self.extracted_types()
