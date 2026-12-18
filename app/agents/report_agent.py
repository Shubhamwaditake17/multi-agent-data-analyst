"""Report Agent: writes a concise, data-grounded executive report."""
from __future__ import annotations

from typing import Any

from app.gateway import GatewayAuthError, GatewayError, LLMGateway
from app.middleware import FAILED, SUCCESS
from app.state import AnalystState

SYSTEM = """You are the Report Agent of a data analysis team writing for executives.
Use ONLY the numbers in the result table provided; never invent figures. Be concise.
Write Markdown with exactly these sections:
### Headline
<one sentence answering the question with the key number(s)>
### Key findings
- 3 to 4 bullets with concrete values from the table
### Method & caveats
- 1 to 2 bullets: how the figures were produced and any limitation"""


def _fallback_report(state: AnalystState) -> str:
    df = state["result_df"]
    top = df.head(5).to_csv(index=False)
    return (
        f"### Headline\nThe analysis returned {len(df)} rows for: *{state['question']}*\n\n"
        f"### Key findings\n- First rows of the result:\n\n```\n{top}```\n\n"
        f"### Method & caveats\n- Produced with {state.get('language', 'sql').upper()} on the uploaded dataset."
        + (f"\n- {state['caveat']}" if state.get("caveat") else "")
    )


class ReportAgent:
    name = "Report Agent"

    def __init__(self, gateway: LLMGateway) -> None:
        self.gateway = gateway

    def __call__(self, state: AnalystState) -> dict[str, Any]:
        failed = bool(state.get("fatal")) or state.get("verdict") != "approve" or state.get("result_df") is None
        if failed:
            reason = state.get("fatal") or state.get("error") or state.get("critic_feedback") or "Unknown error."
            report = (
                "### Analysis could not be completed\n"
                f"I wasn't able to produce a verified answer after {state.get('retries', 0)} retries.\n\n"
                f"**Reason:** {reason}\n\n"
                "**Try:** rephrasing the question, naming the exact columns, or simplifying the request."
            )
            return {"report": report, "status": "failed", "_summary": "Wrote failure explanation", "_status": FAILED}

        df = state["result_df"]
        chart = state.get("chart_spec", {}).get("chart_type", "none")
        user = (
            f"Question: {state['question']}\nIntent: {state.get('intent', '')}\n"
            f"Code language: {state['language']}\nChart shown: {chart}\n"
            f"Critic caveat: {state.get('caveat') or 'none'}\n"
            f"Result ({len(df)} rows total, first {min(len(df), 40)} shown):\n{df.head(40).to_csv(index=False)}"
        )
        try:
            report = self.gateway.complete(SYSTEM, user)
            mode = "LLM"
        except GatewayAuthError:
            raise
        except GatewayError:
            report, mode = _fallback_report(state), "template"
        return {
            "report": report,
            "status": "complete",
            "_summary": f"Wrote executive report ({mode}, {len(report.split())} words)",
            "_status": SUCCESS,
        }
