"""Planner Agent: turns the question into a step-by-step analytical plan."""
from __future__ import annotations

from typing import Any

from app.agents.common import format_history
from app.gateway import GatewayAuthError, GatewayError, LLMGateway
from app.schemas import PlanOutput
from app.state import AnalystState

SYSTEM = """You are the Planner Agent of a data analysis team.
Break the user's question into a short, concrete analytical plan (2-5 steps) that a
SQL/Python analyst can follow on the tables described. Use only tables and columns that exist;
mention joins explicitly when more than one table is needed.
Reply with JSON only, no commentary:
{"intent": "<one sentence>", "steps": ["<step>", "..."], "expected_output": "<columns and grain of the final table>"}"""


class PlannerAgent:
    name = "Planner Agent"

    def __init__(self, gateway: LLMGateway) -> None:
        self.gateway = gateway

    def __call__(self, state: AnalystState) -> dict[str, Any]:
        parts = [f"Dataset:\n{state['schema_context']}", format_history(state.get("history")), f"Question: {state['question']}"]
        user = "\n\n".join(p for p in parts if p)
        note = ""
        try:
            plan = self.gateway.complete_model(SYSTEM, user, PlanOutput)
            steps, intent, expected = plan.steps, plan.intent.strip(), plan.expected_output.strip()
        except GatewayAuthError:
            raise
        except GatewayError:
            steps = ["Select the relevant columns", "Aggregate or filter to answer the question", "Sort and return a tidy table"]
            intent, expected, note = state["question"], "A tidy table answering the question", " (fallback plan)"
        return {
            "intent": intent,
            "plan": steps,
            "expected_output": expected,
            "_summary": f"Created a {len(steps)}-step plan{note}: {intent[:90]}",
        }
