import pytest
from pydantic import ValidationError

from deal_desk.models import (
    ALL_CLAUSE_TYPES,
    Clause,
    ClauseType,
    NegotiationBrief,
    PlaybookVerdict,
    Redline,
    RiskFlag,
    Severity,
)


def _clause(clause_type: ClauseType, found: bool = True, **extra) -> Clause:
    return Clause(
        clause_type=clause_type,
        found=found,
        source_text="some text" if found else None,
        summary="summary",
        **extra,
    )


def _full_clause_set() -> list[Clause]:
    return [_clause(ct) for ct in ALL_CLAUSE_TYPES]


def test_clause_found_without_source_text_rejected():
    with pytest.raises(ValidationError):
        Clause(clause_type=ClauseType.PAYMENT_TERMS, found=True, source_text=None, summary="x")


def test_clause_not_found_without_source_text_is_fine():
    c = Clause(clause_type=ClauseType.PAYMENT_TERMS, found=False, source_text=None, summary="missing")
    assert c.source_text is None


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("cap_months", -1),
        ("cure_period_days", -5),
        ("net_days", -30),
        ("late_fee_pct_per_month", -1.5),
    ],
)
def test_clause_rejects_negative_numeric_fields(field, bad_value):
    """Guards against malformed tool-call output (e.g. a sub-model hallucinating a
    negative day count) ever reaching the scorer or the final brief."""
    with pytest.raises(ValidationError):
        Clause(
            clause_type=ClauseType.PAYMENT_TERMS,
            found=True,
            source_text="x",
            summary="x",
            **{field: bad_value},
        )


def test_clause_rejects_unknown_clause_type():
    with pytest.raises(ValidationError):
        Clause(clause_type="not_a_real_clause_type", found=True, source_text="x", summary="x")


def test_brief_requires_all_eight_clause_types():
    clauses = _full_clause_set()[:-1]  # drop one
    with pytest.raises(ValidationError, match="missing clauses"):
        NegotiationBrief(
            contract_name="c",
            summary="s",
            clauses=clauses,
            risks=[],
            playbook_verdicts=[],
            redlines=[],
        )


def test_brief_rejects_duplicate_clause_type():
    clauses = _full_clause_set() + [_clause(ALL_CLAUSE_TYPES[0])]
    with pytest.raises(ValidationError, match="duplicate clauses"):
        NegotiationBrief(
            contract_name="c",
            summary="s",
            clauses=clauses,
            risks=[],
            playbook_verdicts=[],
            redlines=[],
        )


def test_brief_requires_redline_for_high_or_medium_risk():
    clauses = _full_clause_set()
    risk = RiskFlag(
        clause_type=ClauseType.LIABILITY_CAP,
        rule_id="liability-cap-12mo",
        severity=Severity.HIGH,
        issue_type="missing",
        rationale="no cap found",
    )
    with pytest.raises(ValidationError, match="missing a redline"):
        NegotiationBrief(
            contract_name="c",
            summary="s",
            clauses=clauses,
            risks=[risk],
            playbook_verdicts=[],
            redlines=[],
        )


def test_brief_accepts_low_risk_without_redline():
    clauses = _full_clause_set()
    risk = RiskFlag(
        clause_type=ClauseType.GOVERNING_LAW,
        rule_id="governing-law-preferred",
        severity=Severity.LOW,
        issue_type="non_standard",
        rationale="unusual jurisdiction",
    )
    brief = NegotiationBrief(
        contract_name="c", summary="s", clauses=clauses, risks=[risk], playbook_verdicts=[], redlines=[]
    )
    assert brief.risks[0].severity == Severity.LOW


def test_brief_valid_with_matching_redline():
    clauses = _full_clause_set()
    risk = RiskFlag(
        clause_type=ClauseType.LIABILITY_CAP,
        rule_id="liability-cap-12mo",
        severity=Severity.HIGH,
        issue_type="missing",
        rationale="no cap found",
    )
    redline = Redline(
        clause_type=ClauseType.LIABILITY_CAP,
        original_text=None,
        suggested_text="Liability is capped at 12 months' fees, mutually.",
        rationale="adds the missing cap",
    )
    brief = NegotiationBrief(
        contract_name="c",
        summary="s",
        clauses=clauses,
        risks=[risk],
        playbook_verdicts=[],
        redlines=[redline],
    )
    assert len(brief.redlines) == 1
