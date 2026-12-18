"""Scripted gateway for harness self-tests and CI (no network, no API key)."""
from __future__ import annotations

import json
from typing import Optional

from app.config import Settings
from app.gateway import LLMGateway
from app.telemetry import record_llm_call


class OracleGateway(LLMGateway):
    """Answers each agent prompt deterministically.

    `sql` is returned by the Code Agent; set `sql_sequence` to script several attempts
    (e.g. a broken query first, then a fixed one) and `prompts` records every user prompt.
    """

    def __init__(self, settings: Settings, sql: str = "SELECT 1 AS value", sql_sequence: Optional[list[str]] = None) -> None:
        super().__init__(settings, provider="groq", model="oracle", api_key="oracle")
        self.sql = sql
        self.sql_sequence = list(sql_sequence or [])
        self.code_calls = 0
        self.prompts: dict[str, list[str]] = {}
        self.critic_verdicts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        agent = next((a for a in ("Planner", "Code", "Critic", "Viz", "Report") if f"You are the {a} Agent" in system), "Other")
        self.prompts.setdefault(agent, []).append(user)
        record_llm_call(provider="groq", model="oracle", latency_ms=1, tokens_in=len(user) // 4, tokens_out=40)
        if agent == "Planner":
            return json.dumps({"intent": "Answer the question", "steps": ["Aggregate", "Sort"], "expected_output": "A tidy table"})
        if agent == "Code":
            if self.sql_sequence:
                sql = self.sql_sequence[min(self.code_calls, len(self.sql_sequence) - 1)]
            else:
                sql = self.sql
            self.code_calls += 1
            return f"LANGUAGE: sql\nEXPLANATION: scripted\n```sql\n{sql}\n```"
        if agent == "Critic":
            verdict = self.critic_verdicts.pop(0) if self.critic_verdicts else "approve"
            return json.dumps({"verdict": verdict, "feedback": "ok" if verdict == "approve" else "please fix"})
        if agent == "Viz":
            return "{}"  # invalid on purpose -> exercises the heuristic fallback
        return "### Headline\nScripted report.\n### Key findings\n- a\n### Method & caveats\n- b"
