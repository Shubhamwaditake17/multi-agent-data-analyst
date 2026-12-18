"""FastAPI service: the same pipeline over REST + Server-Sent Events.

Run:  uvicorn app.api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import hmac
import json
import threading
import time
from collections import defaultdict, deque
from typing import Any, Callable, Iterator, Optional

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.dataset import Dataset
from app.gateway import GatewayError, LLMGateway
from app.history import RunStore
from app.logging_config import configure_logging
from app.qdrant_store import QdrantStore
from app.services import default_dataset, get_run_store, get_store, history_entry, stream_analysis


class HistoryItem(BaseModel):
    question: str
    language: str = ""
    code: str = ""
    summary: str = ""


class AnalyzeRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    provider: Optional[str] = None
    model: Optional[str] = None
    max_retries: Optional[int] = Field(default=None, ge=0, le=5)
    history: list[HistoryItem] = Field(default_factory=list)


class RateLimiter:
    """Sliding-window limiter, per client key (in-memory; use Redis behind multiple replicas)."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            return True


def _json_safe_frame(df: pd.DataFrame, limit: int = 200) -> list[dict[str, Any]]:
    return json.loads(df.head(limit).to_json(orient="records", date_format="iso"))


def serialize_state(state: dict[str, Any]) -> dict[str, Any]:
    """Convert a final pipeline state into a JSON-serialisable response."""
    df = state.get("result_df")
    fig = state.get("figure")
    steps = state.get("steps", [])
    return {
        "status": state.get("status"),
        "error": state.get("error") or state.get("fatal") or None,
        "question": state.get("question"),
        "report": state.get("report"),
        "plan": state.get("plan", []),
        "language": state.get("language"),
        "code": state.get("code"),
        "retries": state.get("retries", 0),
        "columns": [] if df is None else [str(c) for c in df.columns],
        "rows": [] if df is None else _json_safe_frame(df),
        "chart_spec": state.get("chart_spec"),
        "figure": None if fig is None else json.loads(fig.to_json()),
        "steps": steps,
        "usage": {
            "tokens_in": sum(s.get("tokens_in", 0) for s in steps),
            "tokens_out": sum(s.get("tokens_out", 0) for s in steps),
            "llm_calls": sum(s.get("llm_calls", 0) for s in steps),
        },
    }


def create_app(
    settings: Optional[Settings] = None,
    gateway_factory: Optional[Callable[[Optional[str], Optional[str]], LLMGateway]] = None,
    store: Optional[QdrantStore] = None,
    dataset: Optional[Dataset] = None,
    run_store: Optional[RunStore] = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_format)
    api = FastAPI(title="Multi-Agent Data Analyst API", version="1.0.0")
    limiter = RateLimiter(settings.rate_limit_per_minute)
    lazy: dict[str, Any] = {"store": store, "dataset": dataset, "runs": run_store}

    def _store() -> QdrantStore:
        if lazy["store"] is None:
            lazy["store"] = get_store(settings)
        return lazy["store"]

    def _dataset() -> Dataset:
        if lazy["dataset"] is None:
            lazy["dataset"] = default_dataset(settings)
        return lazy["dataset"]

    def _runs() -> RunStore:
        if lazy["runs"] is None:
            lazy["runs"] = get_run_store(settings)
        return lazy["runs"]

    def _gateway(provider: Optional[str], model: Optional[str]) -> LLMGateway:
        try:
            gw = gateway_factory(provider, model) if gateway_factory else LLMGateway(settings, provider, model)
        except GatewayError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not gw.has_key:
            raise HTTPException(400, f"No API key configured for provider '{gw.provider}'.")
        return gw

    def guard(request: Request, x_api_key: Optional[str] = Header(default=None)) -> None:
        if settings.api_key and not hmac.compare_digest(x_api_key or "", settings.api_key):
            raise HTTPException(401, "Invalid or missing X-API-Key header.")
        client = x_api_key or (request.client.host if request.client else "anonymous")
        if not limiter.allow(client):
            raise HTTPException(429, "Rate limit exceeded. Try again in a minute.")

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/ready")
    def ready() -> dict[str, Any]:
        try:
            st = _store()
            ds = _dataset()
        except Exception as exc:
            raise HTTPException(503, f"Not ready: {exc}") from exc
        return {"status": "ready", "qdrant": st.mode, "embedder": st.embedder.name, "tables": list(ds.tables)}

    @api.get("/v1/dataset", dependencies=[Depends(guard)])
    def dataset_info() -> dict[str, Any]:
        ds = _dataset()
        return {
            "tables": {n: {"rows": len(df), "columns": [str(c) for c in df.columns]} for n, df in ds.tables.items()},
            "join_hints": ds.join_hints(),
        }

    def _run(req: AnalyzeRequest) -> tuple[Iterator[tuple[str, dict[str, Any], dict[str, Any]]], LLMGateway]:
        gw = _gateway(req.provider, req.model)
        history = [h.model_dump() for h in req.history]
        return stream_analysis(
            req.question, _dataset(), gw, _store(), settings, history=history, max_retries=req.max_retries
        ), gw

    @api.post("/v1/analyze", dependencies=[Depends(guard)])
    def analyze(req: AnalyzeRequest) -> dict[str, Any]:
        stream, gw = _run(req)
        started, final = time.perf_counter(), {}
        try:
            for _n, _u, acc in stream:
                final = acc
        except GatewayError as exc:
            raise HTTPException(502, str(exc)) from exc
        elapsed = time.perf_counter() - started
        run_id = _runs().save(final, elapsed, gw.provider, gw.model)
        body = serialize_state(final)
        body.update(run_id=run_id, duration_s=round(elapsed, 3), history_entry=history_entry(final))
        return body

    @api.post("/v1/analyze/stream", dependencies=[Depends(guard)])
    def analyze_stream(req: AnalyzeRequest) -> StreamingResponse:
        stream, gw = _run(req)

        def events() -> Iterator[str]:
            started, final = time.perf_counter(), {}
            try:
                for _node, update, acc in stream:
                    final = acc
                    for step in update.get("steps", []):
                        yield f"event: step\ndata: {json.dumps(step)}\n\n"
                elapsed = time.perf_counter() - started
                run_id = _runs().save(final, elapsed, gw.provider, gw.model)
                body = serialize_state(final)
                body.update(run_id=run_id, duration_s=round(elapsed, 3))
                yield f"event: result\ndata: {json.dumps(body)}\n\n"
            except GatewayError as exc:
                yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @api.get("/v1/runs", dependencies=[Depends(guard)])
    def runs(limit: int = 20) -> list[dict[str, Any]]:
        return _runs().list(max(1, min(limit, 100)))

    return api


app = create_app()
