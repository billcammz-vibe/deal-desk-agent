"""Cross-cutting guardrails: retry/backoff on transient failures, structured-output
validation with one automatic repair retry, and an approval gate for side effects."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Generic, Optional, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class ApprovalDenied(Exception):
    """Raised when a side-effecting action is rejected at the approval gate."""


@dataclass
class ApprovalRequest:
    action: str
    description: str
    payload: dict


ApprovalCallback = Callable[[ApprovalRequest], bool]


def auto_approve(_request: ApprovalRequest) -> bool:
    """Approval callback that always says yes -- used by the eval harness and
    non-interactive runs. Explicit and named so it's never silently assumed."""
    return True


def cli_prompt_approve(request: ApprovalRequest) -> bool:
    print(f"\n[approval required] {request.action}: {request.description}")
    answer = input("Approve? [y/N] ").strip().lower()
    return answer in ("y", "yes")


def require_approval(callback: ApprovalCallback, request: ApprovalRequest) -> None:
    if not callback(request):
        raise ApprovalDenied(f"approval denied for action: {request.action}")


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 0.5,
    retry_on: tuple[type[Exception], ...] = (Exception,),
    on_retry: Optional[Callable[[int, Exception], None]] = None,
) -> T:
    """Calls fn() with exponential backoff on the given exception types.
    Re-raises the last exception once max_attempts is exhausted."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except retry_on as exc:  # noqa: PERF203 - clarity over micro-perf here
            last_exc = exc
            if on_retry:
                on_retry(attempt, exc)
            if attempt == max_attempts:
                break
            time.sleep(base_delay_seconds * (2 ** (attempt - 1)))
    assert last_exc is not None
    raise last_exc


class RepairFailed(Exception):
    """Raised when structured output is still invalid after one repair attempt."""

    def __init__(self, model_errors: list[ValidationError]):
        self.model_errors = model_errors
        super().__init__(f"validation failed after {len(model_errors)} attempt(s)")


def validate_with_repair(
    schema: type[T],
    first_attempt: dict,
    repair_fn: Callable[[ValidationError], dict],
    *,
    max_repairs: int = 1,
) -> T:
    """Validates first_attempt against schema. On failure, calls repair_fn with the
    ValidationError (repair_fn is expected to re-prompt the model with the error and
    return new raw args), then validates again. Repeats up to max_repairs times."""
    errors: list[ValidationError] = []
    candidate = first_attempt
    for _ in range(max_repairs + 1):
        try:
            return schema.model_validate(candidate)
        except ValidationError as exc:
            errors.append(exc)
            if len(errors) > max_repairs:
                break
            candidate = repair_fn(exc)
    raise RepairFailed(errors)
