"""Thin wrapper around the Anthropic SDK: client construction, retried calls, and
a helper for a single forced tool-use round trip (used by the LLM-backed tools and
the critic, as opposed to the orchestrator's free multi-tool loop)."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from anthropic import Anthropic, APIConnectionError, APIStatusError, RateLimitError

from deal_desk.guardrails import retry_with_backoff

# Haiku by default everywhere, including the orchestrator and critic -- this keeps
# a run cheap out of the box. Override with ANTHROPIC_MODEL (and, if you want the
# extraction/redline sub-calls on a different tier, ANTHROPIC_TOOL_MODEL) if you
# want the orchestrator/critic reasoning on a stronger model.
DEFAULT_ORCHESTRATOR_MODEL = "claude-haiku-5-5"
DEFAULT_TOOL_MODEL = "claude-haiku-5-5"

RETRYABLE_ERRORS = (APIConnectionError, RateLimitError, APIStatusError)


@lru_cache(maxsize=1)
def get_client() -> Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill it in."
        )
    return Anthropic(api_key=api_key)


def orchestrator_model() -> str:
    return os.environ.get("ANTHROPIC_MODEL", DEFAULT_ORCHESTRATOR_MODEL)


def tool_model() -> str:
    return os.environ.get("ANTHROPIC_TOOL_MODEL", DEFAULT_TOOL_MODEL)


def create_message(**kwargs: Any) -> Any:
    """client.messages.create with retry/backoff on transient API errors."""
    client = get_client()

    def _on_retry(attempt: int, exc: Exception) -> None:
        print(f"[llm] retrying after {type(exc).__name__} (attempt {attempt})")

    return retry_with_backoff(
        lambda: client.messages.create(**kwargs),
        max_attempts=4,
        base_delay_seconds=1.0,
        retry_on=RETRYABLE_ERRORS,
        on_retry=_on_retry,
    )


def forced_tool_call(
    *,
    model: str,
    system: str,
    user_message: str,
    tool: dict,
    max_tokens: int = 2048,
) -> tuple[dict, Any]:
    """Sends a single-turn message with tool_choice forced to `tool`. Returns
    (tool_input_dict, raw_response) so callers can also read token usage."""
    response = create_message(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_message}],
        tools=[tool],
        tool_choice={"type": "tool", "name": tool["name"]},
    )
    for block in response.content:
        if block.type == "tool_use" and block.name == tool["name"]:
            return block.input, response
    raise RuntimeError(f"model did not return the forced tool call {tool['name']!r}")
