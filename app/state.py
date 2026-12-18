"""Shared LangGraph state passed between agents."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict


class AnalystState(TypedDict, total=False):
    """Everything the agents read and write during one analysis run."""

    # input
    question: str
    max_retries: int
    history: list[dict[str, Any]]   # previous turns (question, code, summary) for follow-ups

    # schema agent
    dataset_id: str
    schema_profile: dict[str, Any]
    schema_context: str
    rag: dict[str, Any]

    # planner agent
    intent: str
    plan: list[str]
    expected_output: str

    # code agent
    code: str
    language: str
    code_explanation: str
    result_df: Any
    exec_error: Optional[str]

    # critic agent
    verdict: str          # approve | retry | fail
    critic_feedback: str
    caveat: str
    retries: int

    # viz + report agents
    chart_spec: dict[str, Any]
    figure: Any
    report: str

    # control flow
    status: str           # running | complete | failed | rejected
    error: str
    fatal: str
    steps: Annotated[list[dict[str, Any]], operator.add]


def initial_state(question: str, max_retries: int, history: Optional[list[dict[str, Any]]] = None) -> AnalystState:
    """Create a fresh state for a new question."""
    return AnalystState(
        question=question.strip(),
        max_retries=max_retries,
        history=list(history or []),
        retries=0,
        status="running",
        steps=[],
    )
