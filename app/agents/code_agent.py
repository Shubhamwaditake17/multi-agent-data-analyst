"""Code Agent: writes DuckDB SQL (or pandas) code and executes it safely."""
from __future__ import annotations

import re
from typing import Any

from app.agents.common import format_history
from app.executor import ExecResult, Executor
from app.gateway import LLMGateway, strip_code_fences
from app.guardrails import check_code_safety
from app.middleware import FAILED, SUCCESS
from app.state import AnalystState

SYSTEM = """You are the Code Agent of a data analysis team. Write ONE analysis that answers the plan.

Environment
- The dataset is one or more DuckDB tables listed in the schema (JOIN them when needed).
  In Python every table is also a pandas DataFrame with the same name; `df` is the first table.
- Prefer DuckDB SQL (a single read-only SELECT/WITH). Use Python only when SQL cannot do it.
- Python rules: only pandas (`pd`), numpy (`np`), math, datetime, statistics, re may be used;
  no file or network access; assign the final DataFrame to a variable named `result`.
- Use only columns listed in the schema. Quote identifiers if needed.

Output rules
- Return a single tidy table suited for charting: first column = dimension (category or date),
  following columns = numeric measures. Alias columns clearly, ROUND money/ratios to 2 decimals,
  ORDER sensibly and LIMIT to at most 200 rows.
- For time trends use date_trunc / strftime so rows are grouped by period.

Reply in EXACTLY this format:
LANGUAGE: sql
EXPLANATION: <one sentence>
```sql
<code>
```"""


def parse_code_response(text: str) -> tuple[str, str, str]:
    """Extract (language, explanation, code) from the model reply."""
    lang_match = re.search(r"LANGUAGE:\s*(sql|python)", text, re.I)
    expl_match = re.search(r"EXPLANATION:\s*(.+)", text)
    code = strip_code_fences(text) if "```" in text else re.sub(r"^(LANGUAGE|EXPLANATION):.*$", "", text, flags=re.M).strip()
    if lang_match:
        language = lang_match.group(1).lower()
    else:
        language = "sql" if re.match(r"\s*(select|with)\b", code, re.I) else "python"
    return language, (expl_match.group(1).strip() if expl_match else ""), code


class CodeAgent:
    name = "Code Agent"

    def __init__(self, gateway: LLMGateway, executor: Executor) -> None:
        self.gateway, self.executor = gateway, executor

    def _prompt(self, state: AnalystState) -> str:
        parts = [
            f"Dataset:\n{state['schema_context']}",
            format_history(state.get("history")),
            f"Question: {state['question']}",
            "Plan:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(state.get("plan", []), 1)),
            f"Expected output: {state.get('expected_output', '')}",
        ]
        examples = state.get("rag", {}).get("queries", [])
        if examples:
            parts.append(
                "Verified past queries on this dataset (reuse patterns if helpful):\n"
                + "\n\n".join(f"Q: {e['question']}\n[{e['language']}]\n{e['code']}" for e in examples)
            )
        if state.get("retries", 0) > 0:
            parts.append(
                "Your previous attempt was rejected.\n"
                f"Previous code:\n{state.get('code', '')}\n"
                f"Feedback to fix: {state.get('critic_feedback', '')}\n"
                "Write a corrected version."
            )
        return "\n\n".join(p for p in parts if p)

    def __call__(self, state: AnalystState) -> dict[str, Any]:
        raw = self.gateway.complete(SYSTEM, self._prompt(state))
        language, explanation, code = parse_code_response(raw)

        guard = check_code_safety(code, language)
        if guard.ok:
            result = self.executor.execute(code, language)
        else:
            result = ExecResult(df=None, error=f"Blocked by guardrail: {guard.reason}", duration_s=0.0)

        if result.error:
            summary, status = f"{language.upper()} failed: {result.error[:140]}", FAILED
        else:
            df = result.df
            note = " (truncated)" if result.truncated else ""
            summary = f"Ran {language.upper()} in {result.duration_s:.2f}s → {len(df)} rows × {df.shape[1]} cols{note}"
            status = SUCCESS
        return {
            "code": code,
            "language": language,
            "code_explanation": explanation,
            "result_df": result.df,
            "exec_error": result.error,
            "_summary": summary,
            "_status": status,
        }
