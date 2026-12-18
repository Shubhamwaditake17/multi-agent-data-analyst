"""Execution of generated DuckDB SQL / pandas code against one or more tables."""
from __future__ import annotations

import builtins
import time
from dataclasses import dataclass
from typing import Any, Optional, Protocol

import duckdb
import numpy as np
import pandas as pd

from app.config import Settings
from app.dataset import load_csv  # noqa: F401  (re-exported for convenience)
from app.guardrails import ALLOWED_IMPORTS

SAFE_BUILTIN_NAMES = [
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset",
    "int", "isinstance", "len", "list", "map", "max", "min", "pow", "range", "reversed", "round",
    "set", "slice", "sorted", "str", "sum", "tuple", "zip",
    "Exception", "ValueError", "KeyError", "TypeError", "ZeroDivisionError",
    "True", "False", "None",
]


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"Import of '{name}' is not allowed.")
    return builtins.__import__(name, globals_, locals_, fromlist, level)


@dataclass
class ExecResult:
    df: Optional[pd.DataFrame]
    error: Optional[str]
    duration_s: float
    truncated: bool = False


class Executor(Protocol):
    def execute(self, code: str, language: str) -> ExecResult: ...


class SafeExecutor:
    """In-process engine. Every table is a DuckDB view and a pandas variable of the same name."""

    def __init__(self, tables: dict[str, pd.DataFrame], max_rows: int = 500) -> None:
        self.tables = tables
        self.primary = next(iter(tables))
        self.max_rows = max_rows

    def execute(self, code: str, language: str) -> ExecResult:
        start = time.perf_counter()
        try:
            raw = self._run_sql(code) if language == "sql" else self._run_python(code)
            df, truncated = self._finalize(raw)
            return ExecResult(df, None, round(time.perf_counter() - start, 3), truncated)
        except Exception as exc:
            return ExecResult(None, f"{type(exc).__name__}: {exc}", round(time.perf_counter() - start, 3))

    def _run_sql(self, sql: str) -> pd.DataFrame:
        con = duckdb.connect(":memory:")
        try:
            for name, df in self.tables.items():
                con.register(name, df)
            for setting in ("enable_external_access=false", "memory_limit='1GB'", "threads=2"):
                try:
                    con.execute(f"SET {setting}")
                except Exception:
                    pass  # older DuckDB; keyword guardrail still blocks file readers
            return con.execute(sql.strip().rstrip(";")).df()
        finally:
            con.close()

    def _run_python(self, code: str) -> Any:
        safe_builtins = {n: getattr(builtins, n) for n in SAFE_BUILTIN_NAMES if hasattr(builtins, n)}
        safe_builtins["__import__"] = _safe_import
        namespace: dict[str, Any] = {"__builtins__": safe_builtins, "pd": pd, "np": np}
        for name, df in self.tables.items():
            namespace[name] = df.copy()
        namespace["df"] = namespace[self.primary]
        namespace["tables"] = {n: namespace[n] for n in self.tables}
        exec(compile(code, "<analysis>", "exec"), namespace)  # noqa: S102 - guarded by AST checks
        if "result" not in namespace:
            raise ValueError("Code did not define `result`.")
        return namespace["result"]

    def _finalize(self, raw: Any) -> tuple[pd.DataFrame, bool]:
        if isinstance(raw, pd.Series):
            raw = raw.rename(raw.name or "value").reset_index()
        elif isinstance(raw, pd.DataFrame):
            if not isinstance(raw.index, pd.RangeIndex):
                raw = raw.reset_index()
        elif np.isscalar(raw):
            raw = pd.DataFrame({"value": [raw]})
        else:
            raise TypeError(f"`result` must be a DataFrame, Series or scalar, got {type(raw).__name__}.")
        truncated = len(raw) > self.max_rows
        return raw.head(self.max_rows).reset_index(drop=True), truncated


_RUNNERS: dict[tuple, Any] = {}


def _fingerprint(tables: dict[str, pd.DataFrame], settings: Settings) -> tuple:
    parts = tuple((n, df.shape, int(pd.util.hash_pandas_object(df, index=False).sum())) for n, df in tables.items())
    return parts + (settings.max_result_rows, settings.sandbox_timeout_s, settings.sandbox_memory_mb)


def make_executor(tables: dict[str, pd.DataFrame], settings: Settings) -> Executor:
    """Pick the isolated subprocess sandbox (default) or the in-process engine.

    Sandboxes are cached per dataset fingerprint so the tables are pickled once, not per question.
    """
    if settings.sandbox_mode == "inprocess":
        return SafeExecutor(tables, settings.max_result_rows)
    from app.sandbox import SandboxRunner

    key = _fingerprint(tables, settings)
    if key not in _RUNNERS:
        while len(_RUNNERS) >= 4:  # keep temp files bounded
            _RUNNERS.pop(next(iter(_RUNNERS))).close()
        _RUNNERS[key] = SandboxRunner(
            tables, max_rows=settings.max_result_rows, timeout_s=settings.sandbox_timeout_s, memory_mb=settings.sandbox_memory_mb
        )
    return _RUNNERS[key]
