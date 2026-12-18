"""Child-process entry point for the sandbox: `python -m app.sandbox_worker <tables.pkl>`."""
from __future__ import annotations

import os
import pickle
import sys


def _apply_limits() -> None:
    try:
        import resource
    except ImportError:  # Windows
        return
    cpu = int(os.environ.get("SANDBOX_CPU_S", "0") or 0)
    mem = int(os.environ.get("SANDBOX_MEMORY_MB", "0") or 0)
    if cpu:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    if mem and sys.platform.startswith("linux"):  # RLIMIT_AS is unreliable on macOS
        limit = mem * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def main() -> None:
    out = sys.stdout.buffer
    sys.stdout = sys.stderr  # stray prints must not corrupt the pickled result
    from app.executor import SafeExecutor  # heavy imports happen before limits apply

    with open(sys.argv[1], "rb") as handle:
        tables = pickle.load(handle)
    payload = pickle.loads(sys.stdin.buffer.read())
    _apply_limits()
    result = SafeExecutor(tables, payload["max_rows"]).execute(payload["code"], payload["language"])
    out.write(pickle.dumps(result))
    out.flush()


if __name__ == "__main__":
    main()
