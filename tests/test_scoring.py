import pytest

from deal_desk.models import Clause, ClauseType, IssueType, PlaybookStatus, Severity
from deal_desk.playbook import load_playbook
from deal_desk.scoring import score_clause

PB = load_playbook()


def _rules(clause_type: str):
    return PB.rules_for(clause_type)


def _found(clause_type: ClauseType, **fields) -> Clause:
    return Clause(clause_type=clause_type, found=True, source_text="x", summary="x", **fields)


def _missing(clause_type: ClauseType) -> Clause:
    return Clause(clause_type=clause_type, found=False, source_text=None, summary="not found")


class TestMissingClause:
    @pytest.mark.parametrize("ct", list(ClauseType))
    def test_missing_clause_always_flags_missing_for_every_rule(self, ct):
        clause = _missing(ct)
        rules = _rules(ct.value)
        verdicts, risks = score_clause(clause, rules)
        assert len(verdicts) == len(rules)
        assert all(v.status == PlaybookStatus.MISSING for v in verdicts)
        assert len(risks) == len(rules)
        assert all(r.issue_type == IssueType.MISSING for r in risks)
        for rule, risk in zip(rules, risks):
            assert risk.severity == rule.severity_if_missing


class TestLiabilityCap:
    def test_meets_when_12_months_mutual_1x(self):
        clause = _found(ClauseType.LIABILITY_CAP, cap_months=12, cap_multiple=1.0, mutual=True)
        verdicts, risks = score_clause(clause, _rules("liability_cap"))
        assert verdicts[0].status == PlaybookStatus.MEETS
        assert risks == []

    def test_deviates_when_cap_window_too_short(self):
        clause = _found(ClauseType.LIABILITY_CAP, cap_months=6, cap_multiple=1.0, mutual=True)
        verdicts, risks = score_clause(clause, _rules("liability_cap"))
        assert verdicts[0].status == PlaybookStatus.DEVIATES
        assert risks[0].severity == Severity.HIGH
        assert "6 months" in verdicts[0].gap

    def test_deviates_when_one_sided(self):
        clause = _found(ClauseType.LIABILITY_CAP, cap_months=12, cap_multiple=1.0, mutual=False)
        verdicts, risks = score_clause(clause, _rules("liability_cap"))
        assert verdicts[0].status == PlaybookStatus.DEVIATES
        assert risks[0].issue_type == IssueType.ONE_SIDED

    def test_meets_when_cap_exceeds_minimum(self):
        clause = _found(ClauseType.LIABILITY_CAP, cap_months=24, cap_multiple=1.0, mutual=True)
        verdicts, _ = score_clause(clause, _rules("liability_cap"))
        assert verdicts[0].status == PlaybookStatus.MEETS


class TestTermination:
    def test_meets_both_rules(self):
        clause = _found(ClauseType.TERMINATION, cure_period_days=30, convenience_notice_days=30)
        verdicts, risks = score_clause(clause, _rules("termination"))
        assert {v.status for v in verdicts} == {PlaybookStatus.MEETS}
        assert risks == []

    def test_deviates_when_cure_period_too_short(self):
        clause = _found(ClauseType.TERMINATION, cure_period_days=10, convenience_notice_days=30)
        verdicts, risks = score_clause(clause, _rules("termination"))
        cure_verdict = next(v for v in verdicts if v.rule_id == "termination-cause-cure-30d")
        assert cure_verdict.status == PlaybookStatus.DEVIATES

    def test_deviates_when_no_convenience_termination_right(self):
        clause = _found(ClauseType.TERMINATION, cure_period_days=30, convenience_notice_days=None)
        verdicts, _ = score_clause(clause, _rules("termination"))
        conv_verdict = next(v for v in verdicts if v.rule_id == "termination-convenience-30d")
        assert conv_verdict.status == PlaybookStatus.DEVIATES
        assert "no termination-for-convenience" in conv_verdict.gap


class TestAutoRenewal:
    def test_meets_when_within_thresholds(self):
        clause = _found(ClauseType.AUTO_RENEWAL, renewal_term_months=12, opt_out_notice_days=60)
        verdicts, _ = score_clause(clause, _rules("auto_renewal"))
        assert verdicts[0].status == PlaybookStatus.MEETS

    def test_deviates_when_renewal_term_too_long(self):
        clause = _found(ClauseType.AUTO_RENEWAL, renewal_term_months=24, opt_out_notice_days=60)
        verdicts, risks = score_clause(clause, _rules("auto_renewal"))
        assert verdicts[0].status == PlaybookStatus.DEVIATES
        assert risks[0].severity == Severity.MEDIUM

    def test_deviates_when_opt_out_window_too_long(self):
        clause = _found(ClauseType.AUTO_RENEWAL, renewal_term_months=12, opt_out_notice_days=180)
        verdicts, _ = score_clause(clause, _rules("auto_renewal"))
        assert verdicts[0].status == PlaybookStatus.DEVIATES


class TestPaymentTerms:
    def test_meets_net_30(self):
        clause = _found(ClauseType.PAYMENT_TERMS, net_days=30, late_fee_pct_per_month=1.5)
        verdicts, _ = score_clause(clause, _rules("payment_terms"))
        assert verdicts[0].status == PlaybookStatus.MEETS

    def test_deviates_net_60(self):
        clause = _found(ClauseType.PAYMENT_TERMS, net_days=60, late_fee_pct_per_month=1.5)
        verdicts, _ = score_clause(clause, _rules("payment_terms"))
        assert verdicts[0].status == PlaybookStatus.DEVIATES

    def test_deviates_high_late_fee(self):
        clause = _found(ClauseType.PAYMENT_TERMS, net_days=30, late_fee_pct_per_month=5.0)
        verdicts, _ = score_clause(clause, _rules("payment_terms"))
        assert verdicts[0].status == PlaybookStatus.DEVIATES


class TestIndemnification:
    def test_meets_when_mutual(self):
        clause = _found(ClauseType.INDEMNIFICATION, mutual=True)
        verdicts, risks = score_clause(clause, _rules("indemnification"))
        assert verdicts[0].status == PlaybookStatus.MEETS
        assert risks == []

    def test_deviates_when_one_sided(self):
        clause = _found(ClauseType.INDEMNIFICATION, mutual=False)
        verdicts, risks = score_clause(clause, _rules("indemnification"))
        assert verdicts[0].status == PlaybookStatus.DEVIATES
        assert risks[0].severity == Severity.HIGH
        assert risks[0].issue_type == IssueType.ONE_SIDED


class TestConfidentiality:
    def test_meets_when_survives(self):
        clause = _found(ClauseType.CONFIDENTIALITY, survives_termination=True)
        verdicts, _ = score_clause(clause, _rules("confidentiality"))
        assert verdicts[0].status == PlaybookStatus.MEETS

    def test_deviates_when_does_not_survive(self):
        clause = _found(ClauseType.CONFIDENTIALITY, survives_termination=False)
        verdicts, _ = score_clause(clause, _rules("confidentiality"))
        assert verdicts[0].status == PlaybookStatus.DEVIATES


class TestGoverningLaw:
    def test_meets_preferred_jurisdiction(self):
        clause = _found(ClauseType.GOVERNING_LAW, jurisdiction="Delaware")
        verdicts, _ = score_clause(clause, _rules("governing_law"))
        assert verdicts[0].status == PlaybookStatus.MEETS

    def test_deviates_unusual_jurisdiction(self):
        clause = _found(ClauseType.GOVERNING_LAW, jurisdiction="Nowhereistan")
        verdicts, _ = score_clause(clause, _rules("governing_law"))
        assert verdicts[0].status == PlaybookStatus.DEVIATES


class TestIpAssignment:
    def test_meets_limited_scope(self):
        clause = _found(ClauseType.IP_ASSIGNMENT, assignment_scope="limited")
        verdicts, risks = score_clause(clause, _rules("ip_assignment"))
        assert verdicts[0].status == PlaybookStatus.MEETS
        assert risks == []

    def test_deviates_full_assignment(self):
        clause = _found(ClauseType.IP_ASSIGNMENT, assignment_scope="full")
        verdicts, risks = score_clause(clause, _rules("ip_assignment"))
        assert verdicts[0].status == PlaybookStatus.DEVIATES
        assert risks[0].issue_type == IssueType.ONEROUS
        assert risks[0].severity == Severity.HIGH
