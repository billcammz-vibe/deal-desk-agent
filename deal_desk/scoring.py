"""Deterministic playbook matching and risk scoring.

No LLM call happens in this module. Given an extracted Clause and the PlaybookRule(s)
for its clause_type, this decides MEETS / DEVIATES / MISSING and a severity + issue_type.
Kept separate from deal_desk.tools so it can be unit-tested directly, with no network access
and no mocking of the model.
"""

from __future__ import annotations

from deal_desk.models import (
    Clause,
    ClauseType,
    IssueType,
    PlaybookRule,
    PlaybookVerdict,
    RiskFlag,
    Severity,
)


def _deviation_reason(clause: Clause, rule: PlaybookRule) -> str | None:
    """Returns a human-readable gap description if the clause deviates from the rule,
    else None if it meets the rule. Each clause_type is checked against the specific
    threshold fields relevant to it."""
    ct = clause.clause_type

    if ct == ClauseType.LIABILITY_CAP:
        if rule.min_cap_months is not None and (
            clause.cap_months is None or clause.cap_months < rule.min_cap_months
        ):
            return f"cap window is {clause.cap_months} months, below the required {rule.min_cap_months}"
        if rule.max_cap_multiple is not None and (
            clause.cap_multiple is not None and clause.cap_multiple > rule.max_cap_multiple
        ):
            return f"cap multiple is {clause.cap_multiple}x, above the allowed {rule.max_cap_multiple}x"
        if rule.require_mutual and clause.mutual is False:
            return "cap is one-sided, not mutual"
        return None

    if ct == ClauseType.TERMINATION:
        if rule.min_cure_period_days is not None:
            if clause.cure_period_days is None or clause.cure_period_days < rule.min_cure_period_days:
                return (
                    f"cure period is {clause.cure_period_days} days, below the required "
                    f"{rule.min_cure_period_days}"
                )
            return None
        if rule.max_convenience_notice_days is not None:
            if clause.convenience_notice_days is None:
                return "no termination-for-convenience right found"
            if clause.convenience_notice_days > rule.max_convenience_notice_days:
                return (
                    f"convenience-termination notice is {clause.convenience_notice_days} days, "
                    f"above the allowed {rule.max_convenience_notice_days}"
                )
            return None
        return None

    if ct == ClauseType.AUTO_RENEWAL:
        if rule.max_renewal_term_months is not None and clause.renewal_term_months is not None:
            if clause.renewal_term_months > rule.max_renewal_term_months:
                return (
                    f"renewal term is {clause.renewal_term_months} months, above the allowed "
                    f"{rule.max_renewal_term_months}"
                )
        if rule.max_opt_out_notice_days is not None and clause.opt_out_notice_days is not None:
            if clause.opt_out_notice_days > rule.max_opt_out_notice_days:
                return (
                    f"opt-out notice is {clause.opt_out_notice_days} days, above the allowed "
                    f"{rule.max_opt_out_notice_days}"
                )
        return None

    if ct == ClauseType.PAYMENT_TERMS:
        if rule.max_net_days is not None and clause.net_days is not None:
            if clause.net_days > rule.max_net_days:
                return f"payment terms are Net {clause.net_days}, above the allowed Net {rule.max_net_days}"
        if rule.max_late_fee_pct_per_month is not None and clause.late_fee_pct_per_month is not None:
            if clause.late_fee_pct_per_month > rule.max_late_fee_pct_per_month:
                return (
                    f"late fee is {clause.late_fee_pct_per_month}%/month, above the allowed "
                    f"{rule.max_late_fee_pct_per_month}%/month"
                )
        return None

    if ct == ClauseType.INDEMNIFICATION:
        if rule.require_mutual and clause.mutual is False:
            return "indemnification runs one-way, not mutual"
        return None

    if ct == ClauseType.CONFIDENTIALITY:
        if rule.require_survives_termination and clause.survives_termination is False:
            return "confidentiality obligations do not survive termination"
        return None

    if ct == ClauseType.GOVERNING_LAW:
        if rule.preferred_jurisdictions and clause.jurisdiction:
            if clause.jurisdiction not in rule.preferred_jurisdictions:
                return f"governing law is {clause.jurisdiction}, outside the preferred list"
        return None

    if ct == ClauseType.IP_ASSIGNMENT:
        if rule.disallowed_scope and clause.assignment_scope == rule.disallowed_scope:
            return f"assignment scope is '{clause.assignment_scope}', a full ownership transfer"
        return None

    return None


def score_clause(clause: Clause, rules: list[PlaybookRule]) -> tuple[list[PlaybookVerdict], list[RiskFlag]]:
    """Scores one clause against every playbook rule for its clause_type.
    Returns (verdicts, risks) -- one of each per rule that applies, skipping risks with
    issue_type NONE (a flag is only raised for missing/deviating clauses)."""
    verdicts: list[PlaybookVerdict] = []
    risks: list[RiskFlag] = []

    for rule in rules:
        if not clause.found:
            verdicts.append(
                PlaybookVerdict(
                    clause_type=clause.clause_type,
                    rule_id=rule.id,
                    status="missing",
                    gap="clause not found in contract",
                )
            )
            risks.append(
                RiskFlag(
                    clause_type=clause.clause_type,
                    rule_id=rule.id,
                    severity=rule.severity_if_missing,
                    issue_type=IssueType.MISSING,
                    rationale=f"{rule.title}: clause not found in contract. {rule.rationale}",
                )
            )
            continue

        gap = _deviation_reason(clause, rule)
        if gap is None:
            verdicts.append(
                PlaybookVerdict(
                    clause_type=clause.clause_type, rule_id=rule.id, status="meets", gap=""
                )
            )
            continue

        verdicts.append(
            PlaybookVerdict(clause_type=clause.clause_type, rule_id=rule.id, status="deviates", gap=gap)
        )
        risks.append(
            RiskFlag(
                clause_type=clause.clause_type,
                rule_id=rule.id,
                severity=rule.severity_if_deviates,
                issue_type=_issue_type_for(clause, rule),
                rationale=f"{rule.title}: {gap}. {rule.rationale}",
            )
        )

    return verdicts, risks


def _issue_type_for(clause: Clause, rule: PlaybookRule) -> IssueType:
    if rule.require_mutual and clause.mutual is False:
        return IssueType.ONE_SIDED
    if rule.disallowed_scope and clause.assignment_scope == rule.disallowed_scope:
        return IssueType.ONEROUS
    return IssueType.NON_STANDARD
