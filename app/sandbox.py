"""Subprocess sandbox: hard timeout, memory/CPU limits and a scrubbed environment.

Generated code runs in a child Python process that never sees API keys (the
environment is rebuilt from scratch) and is killed if it exceeds the timeout.
"""
from __future__ import annotations

import atexit
import os
import pickle
import subprocess
import sys
import tempfile
import time

import pandas as pd

from app.config import ROOT_DIR
from app.executor import ExecResult


class SandboxRunner:
    def __init__(self, tables: dict[str, pd.DataFrame], max_rows: int = 500, timeout_s: int = 20, memory_mb: int = 3072) -> None:
        self.max_rows, self.timeout_s, self.memory_mb = max_rows, timeout_s, memory_mb
        handle = tempfile.NamedTemporaryFile(prefix="analyst_tables_", suffix=".pkl", delete=False)
        with handle:
            pickle.dump(tables, handle)
        self._path = handle.name
        atexit.register(self.close)

    def close(self) -> None:
        try:
            os.unlink(self._path)
        except OSError:
            pass

    def _env(self) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": str(ROOT_DIR),
            "PYTHONHASHSEED": "0",
            "SANDBOX_CPU_S": str(self.timeout_s + 5),
            "SANDBOX_MEMORY_MB": str(self.memory_mb),
        }
        for key in ("SYSTEMROOT", "LANG", "LC_ALL", "TMPDIR"):  # needed on some platforms
            if key in os.environ:
                env[key] = os.environ[key]
        return env

    def execute(self, code: str, language: str) -> ExecResult:
        start = time.perf_counter()
        payload = pickle.dumps({"code": code, "language": language, "max_rows": self.max_rows})
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "app.sandbox_worker", self._path],
                input=payload,
                capture_output=True,
                timeout=self.timeout_s,
                cwd=str(ROOT_DIR),
                env=self._env(),
            )
        except subprocess.TimeoutExpired:
            return ExecResult(None, f"Execution timed out after {self.timeout_s}s", round(time.perf_counter() - start, 3))
        if proc.returncode != 0 or not proc.stdout:
            tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no output"]
            return ExecResult(None, f"Sandbox process failed: {tail[0][:200]}", round(time.perf_counter() - start, 3))
        try:
            result: ExecResult = pickle.loads(proc.stdout)  # produced by our own worker
        except Exception as exc:
            return ExecResult(None, f"Sandbox returned unreadable output: {exc}", round(time.perf_counter() - start, 3))
        result.duration_s = round(time.perf_counter() - start, 3)
        return result
