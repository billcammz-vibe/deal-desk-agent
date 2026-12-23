"""The critic's inputs and verdict handling, with the model call replaced by a fake."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from deal_desk import critic
from deal_desk.models import ALL_CLAUSE_TYPES, Clause, NegotiationBrief
from deal_desk.playbook import load_playbook
from deal_desk.run_state import RunState
from deal_desk.trace import Trace

PASSED = {"item": "payment_terms", "finding": "matches the contract", "is_error": False}
FAILED = {"item": "liability_cap", "finding": "severity should be high", "is_error": True}


def _review(monkeypatch, *replies: dict):
    """Runs the critic on a small brief, giving it one fake reply per model call.
    Returns (verdict, the messages the model was sent, trace)."""
    sent: list[str] = []

    def fake_call(**kwargs):
        sent.append(kwargs["user_message"])
        return replies[len(sent) - 1], SimpleNamespace(usage=SimpleNamespace(input_tokens=1, output_tokens=1))

    monkeypatch.setattr(critic, "forced_tool_call", fake_call)
    brief = NegotiationBrief(
        contract_name="c",
        summary="s",
        clauses=[Clause(clause_type=ct, found=False, summary="none") for ct in ALL_CLAUSE_TYPES],
        risks=[],
        playbook_verdicts=[],
        redlines=[],
    )
    trace = Trace.start("test")
    verdict = critic.run_critic(RunState(contract_text="THE CONTRACT", contract_name="c"), brief, trace)
    return verdict, sent, trace


def test_critic_is_given_every_playbook_rule_and_its_severities(monkeypatch):
    _, sent, _ = _review(monkeypatch, {"checks": [PASSED]})
    assert "THE CONTRACT" in sent[0]
    for rule in load_playbook().rules:
        assert rule.model_dump_json(exclude_none=True) in sent[0]


def test_brief_is_approved_when_every_check_passes(monkeypatch):
    verdict, _, _ = _review(monkeypatch, {"checks": [PASSED, PASSED]})
    assert verdict.approved
    assert verdict.notes == []


def test_only_failed_checks_reach_the_revision_notes(monkeypatch):
    verdict, _, _ = _review(monkeypatch, {"checks": [PASSED, FAILED]})
    assert not verdict.approved
    assert verdict.notes == ["liability_cap: severity should be high"]


def test_failed_checks_are_kept_in_the_trace(monkeypatch):
    _, _, trace = _review(monkeypatch, {"checks": [FAILED]})
    assert "severity should be high" in trace.steps[-1].detail


@pytest.mark.parametrize("bad", [{}, {"checks": []}, {"checks": '["a string, not a list"]'}])
def test_malformed_review_is_retried_once(monkeypatch, bad):
    verdict, sent, trace = _review(monkeypatch, bad, {"checks": [PASSED]})
    assert verdict.approved
    assert len(sent) == 2 and "invalid" in sent[1]
    assert trace.total_input_tokens == 2  # the failed attempt is still counted


def test_review_that_stays_malformed_raises_instead_of_approving(monkeypatch):
    with pytest.raises(ValidationError):
        _review(monkeypatch, {}, {})
