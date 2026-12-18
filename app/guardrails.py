"""Guardrails: input validation, code safety checks and result validation."""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class GuardResult:
    ok: bool
    reason: str = ""


# --------------------------------------------------------------------------
# 1. Input guardrail
# --------------------------------------------------------------------------
INJECTION_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts|rules)",
        r"disregard (all |any |the )?(previous|prior|above|system)",
        r"(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)",
        r"\byou are now\b",
        r"\bjailbreak\b",
        r"developer mode",
        r"(drop|truncate|alter) table",
        r"\bos\.system\b|\bsubprocess\b|__import__",
    )
]

ANALYTIC_KEYWORDS = {
    "show", "list", "what", "which", "how", "who", "when", "where", "why", "compare", "comparison",
    "total", "sum", "average", "avg", "mean", "median", "count", "number", "top", "bottom", "best",
    "worst", "highest", "lowest", "most", "least", "trend", "growth", "change", "over", "time",
    "monthly", "weekly", "daily", "yearly", "quarterly", "month", "year", "week", "quarter", "by",
    "per", "each", "distribution", "share", "percent", "percentage", "ratio", "rate", "correlation",
    "versus", "vs", "between", "rank", "group", "breakdown", "summary", "summarize", "analyze",
    "analyse", "plot", "chart", "min", "max", "minimum", "maximum", "forecast",
}


def _tokens(text: str) -> set[str]:
    toks = set(re.findall(r"[a-z0-9]+", text.lower()))
    return toks | {t.rstrip("s") for t in toks if len(t) > 3}


def validate_question(
    question: str, columns: list[str], max_chars: int = 500, allow_followup: bool = False
) -> GuardResult:
    """Check length, prompt-injection patterns and relevance to the dataset.

    With `allow_followup`, short context-dependent questions ("and for Europe?") skip the
    relevance check because they rely on the previous turn.
    """
    q = (question or "").strip()
    if len(q) < 5:
        return GuardResult(False, "Question is too short. Please describe what you want to analyse.")
    if len(q) > max_chars:
        return GuardResult(False, f"Question is too long ({len(q)} chars). Limit: {max_chars}.")
    for pattern in INJECTION_PATTERNS:
        if pattern.search(q):
            return GuardResult(False, "Question looks like a prompt-injection or unsafe instruction and was blocked.")
    if allow_followup:
        return GuardResult(True)
    column_tokens: set[str] = set()
    for col in columns:
        column_tokens |= _tokens(str(col).replace("_", " "))
    if _tokens(q) & (ANALYTIC_KEYWORDS | column_tokens):
        return GuardResult(True)
    return GuardResult(False, "This doesn't look like a question about the dataset. Try mentioning a column or a metric.")


# --------------------------------------------------------------------------
# 2. Code safety guardrail
# --------------------------------------------------------------------------
SQL_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|install|load|export|"
    r"import|call|truncate|grant|vacuum|checkpoint|begin|commit|rollback|use|"
    r"read_csv|read_csv_auto|read_parquet|read_json|read_json_auto|read_text|read_blob|"
    r"parquet_scan|csv_scan|glob|sniff_csv|httpfs)\b",
    re.I,
)

ALLOWED_IMPORTS = {"pandas", "numpy", "math", "datetime", "statistics", "re"}
FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "__import__", "input", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "breakpoint", "exit", "quit", "os", "sys", "subprocess",
    "shutil", "socket", "importlib", "pathlib", "builtins",
}
FORBIDDEN_ATTRS = {
    "to_csv", "to_parquet", "to_excel", "to_json", "to_pickle", "to_sql", "to_feather", "to_hdf",
    "to_clipboard", "read_csv", "read_excel", "read_parquet", "read_json", "read_pickle",
    "read_sql", "read_html", "read_table", "system", "popen", "remove", "unlink", "rmdir",
    "mkdir", "rename", "write", "eval",
}


def _strip_sql(sql: str) -> str:
    """Remove comments and quoted text so keyword scanning only sees real SQL."""
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    sql = re.sub(r'"[^"]*"', '""', sql)
    return sql.strip()


def _check_sql(code: str) -> GuardResult:
    cleaned = _strip_sql(code).rstrip(";").strip()
    if not cleaned:
        return GuardResult(False, "Empty SQL.")
    if ";" in cleaned:
        return GuardResult(False, "Only a single SQL statement is allowed.")
    if not re.match(r"(select|with)\b", cleaned, re.I):
        return GuardResult(False, "Only read-only SELECT / WITH queries are allowed.")
    hit = SQL_FORBIDDEN.search(cleaned)
    if hit:
        return GuardResult(False, f"Forbidden SQL keyword: '{hit.group(0).upper()}'.")
    return GuardResult(True)


def _check_python(code: str) -> GuardResult:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return GuardResult(False, f"Python syntax error: {exc.msg} (line {exc.lineno}).")
    assigns_result = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return GuardResult(False, f"Import of '{alias.name}' is not allowed.")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return GuardResult(False, f"Import from '{node.module}' is not allowed.")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                return GuardResult(False, f"Use of '{node.id}' is not allowed.")
            if node.id == "result" and isinstance(node.ctx, ast.Store):
                assigns_result = True
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in FORBIDDEN_ATTRS:
                return GuardResult(False, f"Access to attribute '{node.attr}' is not allowed.")
    if not assigns_result:
        return GuardResult(False, "Python code must assign the final DataFrame to a variable named `result`.")
    return GuardResult(True)


def check_code_safety(code: str, language: str) -> GuardResult:
    """Static safety check for generated SQL or Python."""
    if not code or not code.strip():
        return GuardResult(False, "No code was generated.")
    return _check_sql(code) if language == "sql" else _check_python(code)


# --------------------------------------------------------------------------
# 3. Result guardrail
# --------------------------------------------------------------------------
def validate_result(df: Optional[pd.DataFrame], error: Optional[str]) -> GuardResult:
    """Catch execution errors, empty results and degenerate outputs."""
    if error:
        return GuardResult(False, f"Execution failed: {error}")
    if df is None:
        return GuardResult(False, "No result was produced.")
    if df.empty:
        return GuardResult(False, "The query returned no rows. Filters may be too strict or wrong.")
    if df.shape[1] == 0:
        return GuardResult(False, "The result has no columns.")
    if df.isna().all().all():
        return GuardResult(False, "Every value in the result is NULL.")
    return GuardResult(True)
