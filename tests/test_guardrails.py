import pytest
from pydantic import BaseModel, ValidationError

from deal_desk.guardrails import (
    ApprovalDenied,
    ApprovalRequest,
    RepairFailed,
    auto_approve,
    require_approval,
    retry_with_backoff,
    validate_with_repair,
)


class Thing(BaseModel):
    name: str
    count: int


def test_retry_with_backoff_succeeds_without_retry():
    assert retry_with_backoff(lambda: 42, base_delay_seconds=0) == 42


def test_retry_with_backoff_retries_then_succeeds():
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ValueError("transient")
        return "ok"

    result = retry_with_backoff(flaky, max_attempts=5, base_delay_seconds=0)
    assert result == "ok"
    assert attempts["n"] == 3


def test_retry_with_backoff_raises_after_exhausting_attempts():
    def always_fails():
        raise ValueError("permanent")

    with pytest.raises(ValueError):
        retry_with_backoff(always_fails, max_attempts=3, base_delay_seconds=0)


def test_retry_with_backoff_only_catches_specified_exceptions():
    def raises_type_error():
        raise TypeError("not retryable here")

    with pytest.raises(TypeError):
        retry_with_backoff(
            raises_type_error, max_attempts=3, base_delay_seconds=0, retry_on=(ValueError,)
        )


def test_validate_with_repair_succeeds_first_try():
    result = validate_with_repair(Thing, {"name": "a", "count": 1}, repair_fn=lambda e: {})
    assert result == Thing(name="a", count=1)


def test_validate_with_repair_fixes_after_one_retry():
    """Simulates a model submitting a bad field (count as a string) and then
    correcting it once told why -- the repair_fn stands in for the re-prompt."""
    bad = {"name": "a", "count": "not-a-number"}
    fixed = {"name": "a", "count": 2}

    result = validate_with_repair(Thing, bad, repair_fn=lambda e: fixed)
    assert result == Thing(name="a", count=2)


def test_validate_with_repair_gives_up_after_max_repairs():
    bad = {"name": "a", "count": "still-not-a-number"}
    with pytest.raises(RepairFailed) as exc_info:
        validate_with_repair(Thing, bad, repair_fn=lambda e: bad, max_repairs=1)
    assert len(exc_info.value.model_errors) == 2


def test_validate_with_repair_rejects_injected_extra_fields_gracefully():
    """An adversarial/malformed tool call might smuggle in unexpected keys; pydantic
    ignores unknown fields by default rather than crashing the pipeline."""
    result = validate_with_repair(
        Thing, {"name": "a", "count": 1, "__proto__": "ignored"}, repair_fn=lambda e: {}
    )
    assert result == Thing(name="a", count=1)


def test_require_approval_passes_when_approved():
    require_approval(auto_approve, ApprovalRequest(action="x", description="d", payload={}))


def test_require_approval_raises_when_denied():
    deny = lambda _request: False
    with pytest.raises(ApprovalDenied):
        require_approval(deny, ApprovalRequest(action="x", description="d", payload={}))
