"""Pydantic models that validate every structured LLM reply."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class PlanOutput(BaseModel):
    intent: str = ""
    steps: list[str] = Field(min_length=1)
    expected_output: str = ""

    @field_validator("steps", mode="before")
    @classmethod
    def _clean_steps(cls, v: Any) -> Any:
        if isinstance(v, list):
            return [str(s) for s in v if str(s).strip()][:6]
        return v


class CriticOutput(BaseModel):
    verdict: Literal["approve", "retry"] = "approve"
    feedback: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _lower(cls, v: Any) -> Any:
        return str(v).strip().lower()


class ChartSpec(BaseModel):
    chart_type: Literal["bar", "line", "scatter", "pie", "histogram", "area", "box", "none"]
    x: Optional[str] = None
    y: list[str] = Field(default_factory=list)
    color: Optional[str] = None
    title: str = ""

    @field_validator("chart_type", mode="before")
    @classmethod
    def _lower(cls, v: Any) -> Any:
        return str(v).strip().lower()

    @field_validator("y", mode="before")
    @classmethod
    def _as_list(cls, v: Any) -> Any:
        if v is None or v == "":
            return []
        return v if isinstance(v, list) else [v]
