"""Execution middleware: timing, status, attempts, LLM usage and structured logs."""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

from app.telemetry import begin_capture, end_capture, summarize

logger = logging.getLogger("analyst.pipeline")

SUCCESS, RETRY, FAILED, SKIPPED = "success", "retry", "failed", "skipped"

# listener(event: "start" | "end", agent_name, record_or_None)
Listener = Callable[[str, str, Optional[dict]], None]


@dataclass
class StepRecord:
    """One row of the step timeline shown in the UI."""

    index: int
    agent: str
    status: str
    attempt: int
    duration_s: float
    summary: str
    error: str = ""
    llm_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    llm_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Middleware:
    """Wraps agent callables so every run is timed, logged and recorded.

    Agents may return the private keys `_summary` and `_status`; the middleware
    strips them from the state update and stores them in the step record.
    """

    def __init__(self, listener: Optional[Listener] = None) -> None:
        self.listener = listener

    def _emit(self, event: str, agent: str, record: Optional[dict]) -> None:
        if self.listener:
            try:
                self.listener(event, agent, record)
            except Exception:  # UI problems must never break the pipeline
                logger.debug("listener error ignored", exc_info=True)

    def wrap(self, agent_name: str, fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
        def node(state: dict) -> dict:
            index = len(state.get("steps", [])) + 1
            attempt = int(state.get("retries", 0)) + 1
            self._emit("start", agent_name, None)
            token, calls = begin_capture()
            started = time.perf_counter()
            error = ""
            try:
                update = dict(fn(state) or {})
                summary = str(update.pop("_summary", ""))
                status = str(update.pop("_status", SUCCESS))
            except Exception as exc:
                logger.exception("%s crashed", agent_name)
                error = f"{type(exc).__name__}: {exc}"
                update = {"fatal": f"{agent_name} failed: {exc}"}
                summary, status = error, FAILED
            finally:
                end_capture(token)
            record = StepRecord(
                index=index,
                agent=agent_name,
                status=status,
                attempt=attempt,
                duration_s=round(time.perf_counter() - started, 3),
                summary=summary,
                error=error,
                **summarize(calls),
            ).to_dict()
            logger.info(
                "step=%s agent=%s status=%s attempt=%s duration=%.3fs llm_calls=%s tokens=%s/%s",
                index, agent_name, status, attempt, record["duration_s"],
                record["llm_calls"], record["tokens_in"], record["tokens_out"],
            )
            update["steps"] = [record]
            self._emit("end", agent_name, record)
            return update

        return node
