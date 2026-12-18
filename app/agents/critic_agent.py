"""Critic Agent: audits the execution result and approves or requests a retry."""
from __future__ import annotations

from typing import Any

from app.gateway import GatewayAuthError, GatewayError, LLMGateway
from app.guardrails import validate_result
from app.middleware import FAILED, RETRY, SUCCESS
from app.qdrant_store import QdrantStore
from app.schemas import CriticOutput
from app.state import AnalystState

SYSTEM = """You are the Critic Agent of a data analysis team. Audit whether the code and its
result correctly answer the question. Check: right tables/columns and aggregation, correct joins
(no duplicated rows), sensible grain, correct sorting/limits, plausible values, and that the table
is suitable for charting. Approve unless there is a clear error or mismatch. Reply with JSON only:
{"verdict": "approve" | "retry", "feedback": "<specific fix instructions if retry, else a short note>"}"""


class CriticAgent:
    name = "Critic Agent"

    def __init__(self, gateway: LLMGateway, store: QdrantStore) -> None:
        self.gateway, self.store = gateway, store

    def __call__(self, state: AnalystState) -> dict[str, Any]:
        retries, max_retries = int(state.get("retries", 0)), int(state.get("max_retries", 2))
        df = state.get("result_df")

        # 1) Deterministic guardrail on the result
        guard = validate_result(df, state.get("exec_error"))
        if not guard.ok:
            return self._reject(guard.reason, retries, max_retries)

        # 2) LLM audit of semantic correctness
        user = (
            f"Question: {state['question']}\nPlan intent: {state.get('intent', '')}\n"
            f"Expected output: {state.get('expected_output', '')}\n"
            f"Code ({state['language']}):\n{state['code']}\n\n"
            f"Result shape: {df.shape[0]} rows × {df.shape[1]} cols\n"
            f"dtypes: {dict(df.dtypes.astype(str))}\n"
            f"First rows:\n{df.head(10).to_csv(index=False)}"
        )
        try:
            out = self.gateway.complete_model(SYSTEM, user, CriticOutput)
            verdict, feedback = out.verdict, out.feedback.strip()
        except GatewayAuthError:
            raise
        except GatewayError:
            verdict, feedback = "approve", "Critic LLM unavailable; approved on guardrail checks only."

        if verdict == "retry":
            if retries < max_retries:
                return self._reject(feedback or "Result does not answer the question.", retries, max_retries)
            # Retries exhausted but result is structurally valid: ship it with a caveat.
            return {
                "verdict": "approve",
                "critic_feedback": feedback,
                "caveat": f"Approved after {retries} retries with open concerns: {feedback}",
                "_summary": f"Retry budget used up; approved valid result with caveat: {feedback[:100]}",
                "_status": SUCCESS,
            }

        self.store.remember_query(
            state["dataset_id"], state["question"], state["code"], state["language"],
            f"{df.shape[0]} rows × {df.shape[1]} cols",
        )
        return {
            "verdict": "approve",
            "critic_feedback": feedback,
            "caveat": "",
            "_summary": f"Approved; saved to verified-query memory. {feedback[:110]}",
            "_status": SUCCESS,
        }

    @staticmethod
    def _reject(reason: str, retries: int, max_retries: int) -> dict[str, Any]:
        if retries < max_retries:
            return {
                "verdict": "retry",
                "critic_feedback": reason,
                "retries": retries + 1,
                "_summary": f"Retry {retries + 1}/{max_retries}: {reason[:130]}",
                "_status": RETRY,
            }
        return {
            "verdict": "fail",
            "critic_feedback": reason,
            "error": reason,
            "_summary": f"Failed after {retries} retries: {reason[:120]}",
            "_status": FAILED,
        }
