"""Per-step LLM usage capture (latency + token counts) via a context variable."""
from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any, Optional

_calls: ContextVar[Optional[list[dict[str, Any]]]] = ContextVar("llm_calls", default=None)


def begin_capture() -> tuple[Token, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    return _calls.set(calls), calls


def end_capture(token: Token) -> None:
    _calls.reset(token)


def record_llm_call(**info: Any) -> None:
    """Called by the gateway after each LLM request."""
    bucket = _calls.get()
    if bucket is not None:
        bucket.append(info)


def summarize(calls: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "llm_calls": len(calls),
        "tokens_in": int(sum(c.get("tokens_in", 0) for c in calls)),
        "tokens_out": int(sum(c.get("tokens_out", 0) for c in calls)),
        "llm_ms": int(sum(c.get("latency_ms", 0) for c in calls)),
    }
