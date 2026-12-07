from deal_desk.models import (
    Clause,
    ClauseType,
    NegotiationBrief,
    PlaybookStatus,
    PlaybookVerdict,
    Redline,
    RiskFlag,
    Severity,
)
from eval.metrics import (
    Confusion,
    contract_success,
    extraction_confusion,
    field_accuracy,
    verdict_accuracy,
)
from eval.gold_utils import gold_clauses_for, gold_scoring


def _clause(ct: ClauseType, found: bool, **fields) -> Clause:
    return Clause(
        clause_type=ct,
        found=found,
        source_text="x" if found else None,
        summary="s",
        **fields,
    )


def test_extraction_confusion_all_correct():
    gold = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, True), "payment_terms": _clause(ClauseType.PAYMENT_TERMS, False)}
    pred = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, True), "payment_terms": _clause(ClauseType.PAYMENT_TERMS, False)}
    c = extraction_confusion(gold, pred)
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 0, 0, 1)
    assert c.precision == 1.0 and c.recall == 1.0 and c.f1 == 1.0


def test_extraction_confusion_false_negative():
    gold = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, True)}
    pred = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, False)}
    c = extraction_confusion(gold, pred)
    assert (c.tp, c.fp, c.fn, c.tn) == (0, 0, 1, 0)
    assert c.recall == 0.0


def test_extraction_confusion_false_positive():
    gold = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, False)}
    pred = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, True)}
    c = extraction_confusion(gold, pred)
    assert (c.tp, c.fp, c.fn, c.tn) == (0, 1, 0, 0)
    assert c.precision == 0.0


def test_extraction_confusion_missing_prediction_counts_as_not_found():
    """Edge case: the predicted brief has no entry at all for a clause type (should
    not happen given NegotiationBrief's validator, but the metric must not crash)."""
    gold = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, True)}
    c = extraction_confusion(gold, {})
    assert c.fn == 1


def test_confusion_add_accumulates():
    a = Confusion(tp=1, fp=2, fn=3, tn=4)
    b = Confusion(tp=1, fp=1, fn=1, tn=1)
    a.add(b)
    assert (a.tp, a.fp, a.fn, a.tn) == (2, 3, 4, 5)


def test_field_accuracy_only_counts_mutually_found_clauses():
    gold = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, True, cap_months=12)}
    pred = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, False)}  # pred says not found
    result = field_accuracy(gold, pred)
    assert result.total == 0  # no fields compared, since pred didn't find it


def test_field_accuracy_counts_matches_and_mismatches():
    gold = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, True, cap_months=12, cap_multiple=1.0, mutual=True)}
    pred = {"liability_cap": _clause(ClauseType.LIABILITY_CAP, True, cap_months=6, cap_multiple=1.0, mutual=True)}
    result = field_accuracy(gold, pred)
    assert result.total == 3
    assert result.matches == 2  # cap_months differs, the other two match


def test_field_accuracy_none_equals_none():
    gold = {"termination": _clause(ClauseType.TERMINATION, True, cure_period_days=30, convenience_notice_days=None)}
    pred = {"termination": _clause(ClauseType.TERMINATION, True, cure_period_days=30, convenience_notice_days=None)}
    result = field_accuracy(gold, pred)
    assert result.matches == result.total == 2


def test_verdict_accuracy_and_contract_success_with_real_gold_data():
    gold_json = {"contract_id": "t", "clauses": {
        "payment_terms": {"found": True, "net_days": 30, "late_fee_pct_per_month": 1.5},
        "termination": {"found": True, "cure_period_days": 30, "convenience_notice_days": 30},
        "liability_cap": {"found": True, "cap_months": 12, "cap_multiple": 1.0, "mutual": True},
        "indemnification": {"found": True, "mutual": True},
        "confidentiality": {"found": True, "survives_termination": True},
        "governing_law": {"found": True, "jurisdiction": "Delaware"},
        "auto_renewal": {"found": True, "renewal_term_months": 12, "opt_out_notice_days": 60},
        "ip_assignment": {"found": True, "assignment_scope": "limited"},
    }}
    gold_clauses = gold_clauses_for(gold_json)
    gold_verdicts, _ = gold_scoring(gold_clauses)

    # A brief that exactly matches gold on every clause/verdict.
    brief = NegotiationBrief(
        contract_name="t",
        summary="s",
        clauses=list(gold_clauses.values()),
        risks=[],
        playbook_verdicts=[
            PlaybookVerdict(clause_type=ct, rule_id=rule_id, status=v.status, gap=v.gap)
            for (ct, rule_id), v in gold_verdicts.items()
        ],
        redlines=[],
    )

    va = verdict_accuracy(gold_verdicts, brief)
    assert va.accuracy == 1.0
    assert contract_success(gold_clauses, gold_verdicts, brief) is True


def test_contract_success_fails_on_single_mismatched_verdict():
    gold_clauses = {"governing_law": _clause(ClauseType.GOVERNING_LAW, True, jurisdiction="Delaware")}
    gold_verdicts, _ = gold_scoring(gold_clauses)

    wrong_verdicts = [
        PlaybookVerdict(clause_type=ClauseType.GOVERNING_LAW, rule_id=rule_id, status=PlaybookStatus.DEVIATES, gap="wrong")
        for (_ct, rule_id) in gold_verdicts
    ]
    brief = NegotiationBrief(
        contract_name="t",
        summary="s",
        clauses=[gold_clauses["governing_law"]] + [
            Clause(clause_type=ct, found=False, summary="s")
            for ct in ClauseType
            if ct != ClauseType.GOVERNING_LAW
        ],
        risks=[],
        playbook_verdicts=wrong_verdicts,
        redlines=[],
    )
    assert contract_success(gold_clauses, gold_verdicts, brief) is False
