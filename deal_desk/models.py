"""Pydantic schemas: the single source of truth for every structured shape in the system.

Nothing downstream (scoring, the brief, the eval harness) ever touches unvalidated
model output -- raw tool-call arguments are parsed through these classes first.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class ClauseType(str, Enum):
    PAYMENT_TERMS = "payment_terms"
    TERMINATION = "termination"
    LIABILITY_CAP = "liability_cap"
    INDEMNIFICATION = "indemnification"
    CONFIDENTIALITY = "confidentiality"
    GOVERNING_LAW = "governing_law"
    AUTO_RENEWAL = "auto_renewal"
    IP_ASSIGNMENT = "ip_assignment"


ALL_CLAUSE_TYPES = tuple(ClauseType)


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class IssueType(str, Enum):
    MISSING = "missing"
    ONE_SIDED = "one_sided"
    NON_STANDARD = "non_standard"
    AMBIGUOUS = "ambiguous"
    ONEROUS = "onerous"
    NONE = "none"  # clause meets the playbook position; no issue


class PlaybookStatus(str, Enum):
    MEETS = "meets"
    DEVIATES = "deviates"
    MISSING = "missing"


class Clause(BaseModel):
    """One extracted clause. Structured, clause-type-specific facts are optional
    flat fields (populated only for the relevant clause_type) rather than a full
    discriminated union, to keep the tool-call input schema simple -- a deliberate
    simplification for this project's scope."""

    clause_type: ClauseType
    found: bool
    source_text: Optional[str] = Field(
        default=None, description="Verbatim quote from the contract, or null if not found."
    )
    summary: str = Field(description="One-line plain-English paraphrase.")

    # liability_cap
    cap_months: Optional[int] = Field(default=None, ge=0)
    cap_multiple: Optional[float] = Field(default=None, ge=0)
    # liability_cap / indemnification
    mutual: Optional[bool] = None
    # termination
    cure_period_days: Optional[int] = Field(default=None, ge=0)
    convenience_notice_days: Optional[int] = Field(default=None, ge=0)
    # auto_renewal
    renewal_term_months: Optional[int] = Field(default=None, ge=0)
    opt_out_notice_days: Optional[int] = Field(default=None, ge=0)
    # payment_terms
    net_days: Optional[int] = Field(default=None, ge=0)
    late_fee_pct_per_month: Optional[float] = Field(default=None, ge=0)
    # confidentiality
    survives_termination: Optional[bool] = None
    # governing_law
    jurisdiction: Optional[str] = None
    # ip_assignment: "full" | "limited" | "none"
    assignment_scope: Optional[str] = None

    @model_validator(mode="after")
    def _source_text_required_when_found(self) -> "Clause":
        if self.found and not self.source_text:
            raise ValueError(f"clause {self.clause_type} marked found=true but has no source_text")
        return self


class PlaybookRule(BaseModel):
    id: str
    clause_type: ClauseType
    title: str
    preferred_position: str
    rationale: str
    severity_if_missing: Severity
    severity_if_deviates: Severity
    # thresholds -- all optional, interpreted per clause_type by deal_desk.scoring
    min_cap_months: Optional[int] = None
    max_cap_multiple: Optional[float] = None
    require_mutual: Optional[bool] = None
    min_cure_period_days: Optional[int] = None
    max_convenience_notice_days: Optional[int] = None
    max_renewal_term_months: Optional[int] = None
    max_opt_out_notice_days: Optional[int] = None
    max_net_days: Optional[int] = None
    max_late_fee_pct_per_month: Optional[float] = None
    require_survives_termination: Optional[bool] = None
    preferred_jurisdictions: Optional[list[str]] = None
    disallowed_scope: Optional[str] = None


class RiskFlag(BaseModel):
    clause_type: ClauseType
    rule_id: str
    severity: Severity
    issue_type: IssueType
    rationale: str


class PlaybookVerdict(BaseModel):
    clause_type: ClauseType
    rule_id: str
    status: PlaybookStatus
    gap: str = Field(description="Why it deviates/is missing; empty string if it meets the rule.")


class Redline(BaseModel):
    clause_type: ClauseType
    original_text: Optional[str] = None
    suggested_text: str
    rationale: str


class CriticCheck(BaseModel):
    item: str
    finding: str
    is_error: bool


class CriticReview(BaseModel):
    """The critic's raw submission. An empty review is invalid, so it can't pass as an approval."""

    checks: list[CriticCheck] = Field(min_length=1)


class NegotiationBrief(BaseModel):
    schema_version: str = "1.0"
    contract_name: str
    summary: str
    clauses: list[Clause]
    risks: list[RiskFlag]
    playbook_verdicts: list[PlaybookVerdict]
    redlines: list[Redline]

    @field_validator("clauses")
    @classmethod
    def _exactly_one_clause_per_type(cls, clauses: list[Clause]) -> list[Clause]:
        seen = [c.clause_type for c in clauses]
        missing = [ct for ct in ALL_CLAUSE_TYPES if ct not in seen]
        if missing:
            raise ValueError(f"missing clauses for: {', '.join(m.value for m in missing)}")
        dupes = {ct for ct in seen if seen.count(ct) > 1}
        if dupes:
            raise ValueError(f"duplicate clauses for: {', '.join(d.value for d in dupes)}")
        return clauses

    @model_validator(mode="after")
    def _non_low_risks_need_redlines(self) -> "NegotiationBrief":
        needs_redline = {
            r.clause_type for r in self.risks if r.severity in (Severity.HIGH, Severity.MEDIUM)
        }
        have_redline = {r.clause_type for r in self.redlines}
        missing = needs_redline - have_redline
        if missing:
            raise ValueError(
                f"clauses with high/medium risk are missing a redline: "
                f"{', '.join(m.value for m in missing)}"
            )
        return self
