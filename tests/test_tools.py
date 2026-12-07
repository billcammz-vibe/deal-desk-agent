from deal_desk.models import Clause, ClauseType
from deal_desk.run_state import RunState
from deal_desk.tools import execute_tool, run_assess_risk, run_lookup_playbook_rule
from deal_desk.trace import Trace


def _run_state() -> RunState:
    return RunState(contract_text="irrelevant for these tests", contract_name="test-contract")


def test_lookup_playbook_rule_returns_text_for_known_type():
    rs = _run_state()
    result = run_lookup_playbook_rule(rs, ["liability_cap"])
    assert "liability-cap-12mo" in result
    assert "12 months" in result


def test_lookup_playbook_rule_batches_multiple_types():
    rs = _run_state()
    result = run_lookup_playbook_rule(rs, ["liability_cap", "termination"])
    assert "liability_cap" in result
    assert "termination" in result
    assert result.count("\n") >= 2  # termination has 2 rules + 1 for liability_cap


def test_assess_risk_errors_cleanly_when_not_yet_extracted():
    """Edge case: the model calls assess_risk before extract_clauses. The tool must
    return a clear error string, not raise and crash the orchestrator loop."""
    rs = _run_state()
    result = run_assess_risk(rs, ["liability_cap"])
    assert "ERROR" in result
    assert "extract_clauses" in result
    assert ClauseType.LIABILITY_CAP not in rs.verdicts


def test_assess_risk_populates_run_state_after_extraction():
    rs = _run_state()
    rs.clauses[ClauseType.LIABILITY_CAP] = Clause(
        clause_type=ClauseType.LIABILITY_CAP,
        found=True,
        source_text="x",
        summary="x",
        cap_months=12,
        cap_multiple=1.0,
        mutual=True,
    )
    result = run_assess_risk(rs, ["liability_cap"])
    assert "meets playbook" in result
    assert ClauseType.LIABILITY_CAP in rs.verdicts
    assert rs.risks[ClauseType.LIABILITY_CAP] == []


def test_execute_tool_reports_unknown_tool_as_error():
    rs = _run_state()
    trace = Trace.start("test")
    observation, is_error = execute_tool("not_a_real_tool", {}, rs, trace)
    assert is_error is True
    assert "unknown tool" in observation


def test_execute_tool_catches_exceptions_as_tool_errors_not_crashes():
    """Edge case: a malformed/adversarial tool call (missing a required key) must
    surface as an is_error tool_result the orchestrator can react to, never a crash."""
    rs = _run_state()
    trace = Trace.start("test")
    observation, is_error = execute_tool("assess_risk", {}, rs, trace)  # missing clause_types
    assert is_error is True
    assert "ERROR" in observation
