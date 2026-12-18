"""SQLite run history: powers the history sidebar and the observability dashboard."""
from __future__ import annotations

import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL,
    provider TEXT, model TEXT, status TEXT,
    retries INTEGER, duration_s REAL, result_rows INTEGER,
    language TEXT, code TEXT, report TEXT, chart_spec TEXT, result_csv TEXT,
    tokens_in INTEGER, tokens_out INTEGER, steps TEXT
)"""


class RunStore:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as con:
            con.execute(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def save(self, state: dict[str, Any], elapsed: float, provider: str, model: str) -> int:
        steps = state.get("steps", [])
        df: Optional[pd.DataFrame] = state.get("result_df")
        with self._conn() as con:
            cur = con.execute(
                "INSERT INTO runs (created_at, question, provider, model, status, retries, duration_s, result_rows,"
                " language, code, report, chart_spec, result_csv, tokens_in, tokens_out, steps)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    state.get("question", ""),
                    provider, model,
                    state.get("status", "unknown"),
                    int(state.get("retries", 0)),
                    round(elapsed, 3),
                    0 if df is None else len(df),
                    state.get("language", ""),
                    state.get("code", ""),
                    state.get("report", ""),
                    json.dumps(state.get("chart_spec") or {}),
                    None if df is None else df.head(300).to_csv(index=False),
                    sum(s.get("tokens_in", 0) for s in steps),
                    sum(s.get("tokens_out", 0) for s in steps),
                    json.dumps(steps),
                ),
            )
            return int(cur.lastrowid)

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT id, created_at, question, provider, model, status, retries, duration_s, result_rows"
                " FROM runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get(self, run_id: int) -> Optional[dict[str, Any]]:
        with self._conn() as con:
            row = con.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["steps"] = json.loads(data["steps"] or "[]")
        data["chart_spec"] = json.loads(data["chart_spec"] or "{}")
        csv = data.pop("result_csv")
        data["result_df"] = pd.read_csv(io.StringIO(csv)) if csv else None
        return data

    def metrics(self) -> pd.DataFrame:
        with self._conn() as con:
            return pd.read_sql_query(
                "SELECT id, created_at, status, retries, duration_s, result_rows, tokens_in, tokens_out, provider, model"
                " FROM runs ORDER BY id", con,
            )
