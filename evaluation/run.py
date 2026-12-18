"""Evaluation harness.

    python -m evaluation.run --provider groq --limit 10
    python -m evaluation.run --provider gemini --compare-no-retry
    python -m evaluation.run --dry-run            # plumbing check with an oracle (no LLM)

Writes JSON + Markdown reports to evaluation/results/.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from typing import Any, Optional

import duckdb
import pandas as pd

from app.config import ROOT_DIR, Settings, get_settings
from app.dataset import Dataset
from app.gateway import GatewayError, LLMGateway
from app.qdrant_store import QdrantStore
from app.services import default_dataset, run_analysis
from evaluation.cases import CASES, Case
from evaluation.oracle import OracleGateway
from evaluation.scoring import results_match

RESULTS_DIR = ROOT_DIR / "evaluation" / "results"


def reference_result(dataset: Dataset, sql: str) -> pd.DataFrame:
    con = duckdb.connect(":memory:")
    try:
        for name, df in dataset.tables.items():
            con.register(name, df)
        return con.execute(sql).df()
    finally:
        con.close()


def evaluate(
    cases: list[Case],
    dataset: Dataset,
    settings: Settings,
    store: QdrantStore,
    gateway_for: Any,
    max_retries: int,
    sleep_s: float = 0.0,
    progress: Any = print,
) -> dict[str, Any]:
    """Run every case; returns a JSON-serialisable report."""
    rows: list[dict[str, Any]] = []
    for i, case in enumerate(cases, 1):
        expected = reference_result(dataset, case.sql)
        started = time.perf_counter()
        error = ""
        try:
            state = run_analysis(case.question, dataset, gateway_for(case), store, settings, max_retries=max_retries)
        except GatewayError as exc:
            state, error = {}, str(exc)
        elapsed = time.perf_counter() - started
        executed = state.get("result_df") is not None
        match = results_match(expected, state.get("result_df"))
        steps = state.get("steps", [])
        rows.append({
            "id": case.id, "difficulty": case.difficulty, "question": case.question,
            "executed": executed, "correct": match.ok, "reason": match.reason or error,
            "status": state.get("status", "error"), "retries": state.get("retries", 0),
            "latency_s": round(elapsed, 2),
            "tokens_in": sum(s.get("tokens_in", 0) for s in steps),
            "tokens_out": sum(s.get("tokens_out", 0) for s in steps),
            "code": state.get("code", ""),
        })
        progress(f"[{i}/{len(cases)}] {case.id} {'PASS' if match.ok else 'FAIL'}  {elapsed:.1f}s  retries={rows[-1]['retries']}  {match.reason}")
        if sleep_s:
            time.sleep(sleep_s)
    df = pd.DataFrame(rows)
    by_diff = {
        d: round(float(g["correct"].mean() * 100), 1) for d, g in df.groupby("difficulty")
    } if len(df) else {}
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "max_retries": max_retries,
        "n_cases": len(df),
        "accuracy_pct": round(float(df["correct"].mean() * 100), 1) if len(df) else 0.0,
        "execution_success_pct": round(float(df["executed"].mean() * 100), 1) if len(df) else 0.0,
        "avg_retries": round(float(df["retries"].mean()), 2) if len(df) else 0.0,
        "avg_latency_s": round(float(df["latency_s"].mean()), 2) if len(df) else 0.0,
        "total_tokens": int(df["tokens_in"].sum() + df["tokens_out"].sum()) if len(df) else 0,
        "accuracy_by_difficulty": by_diff,
        "cases": rows,
    }


def to_markdown(report: dict[str, Any], title: str) -> str:
    lines = [
        f"## {title}", "",
        f"- Cases: **{report['n_cases']}**  ·  retry budget: **{report['max_retries']}**",
        f"- Answer accuracy: **{report['accuracy_pct']}%**  ·  execution success: **{report['execution_success_pct']}%**",
        f"- Avg latency: **{report['avg_latency_s']}s**  ·  avg retries: **{report['avg_retries']}**  ·  tokens: **{report['total_tokens']:,}**",
        "", "| Difficulty | Accuracy |", "|---|---|",
    ]
    lines += [f"| {d} | {a}% |" for d, a in report["accuracy_by_difficulty"].items()]
    return "\n".join(lines) + "\n"


def _save(report: dict[str, Any], name: str, title: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(report, indent=2))
    (RESULTS_DIR / f"{name}.md").write_text(to_markdown(report, title))


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["gemini", "groq"], default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases")
    ap.add_argument("--difficulty", choices=["easy", "medium", "hard"], default=None)
    ap.add_argument("--retries", type=int, default=None, help="critic retry budget (default: MAX_RETRIES)")
    ap.add_argument("--compare-no-retry", action="store_true", help="also run with retries disabled (ablation)")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between cases (rate limits)")
    ap.add_argument("--dry-run", action="store_true", help="use the scripted oracle instead of an LLM")
    args = ap.parse_args(argv)

    settings = get_settings()
    dataset = default_dataset(settings)
    store = QdrantStore(settings)
    cases = [c for c in CASES if not args.difficulty or c.difficulty == args.difficulty][: args.limit]

    if args.dry_run:
        gateway_for = lambda case: OracleGateway(settings, sql=case.sql)  # noqa: E731
        suffix = "_dryrun"
    else:
        gw = LLMGateway(settings, args.provider, args.model)
        if not gw.has_key:
            raise SystemExit(f"No API key configured for {gw.provider}. Set it in .env.")
        gateway_for = lambda case: gw  # noqa: E731
        suffix = ""
        print(f"Evaluating with {gw.label}")

    retries = settings.max_retries if args.retries is None else args.retries
    report = evaluate(cases, dataset, settings, store, gateway_for, retries, args.sleep)
    _save(report, f"latest{suffix}", f"Evaluation ({retries} retries)")
    print("\n" + to_markdown(report, f"Evaluation ({retries} retries)"))
    if args.compare_no_retry:
        base = evaluate(cases, dataset, settings, store, gateway_for, 0, args.sleep)
        _save(base, f"latest_no_retry{suffix}", "Evaluation (no retries)")
        print(to_markdown(base, "Evaluation (no retries)"))
        print(f"Critic retry loop effect: {base['accuracy_pct']}% → {report['accuracy_pct']}%")


if __name__ == "__main__":
    main()
