"""Shared service helpers used by the Streamlit app, the REST API and the eval harness."""
from __future__ import annotations

import threading
import time
from typing import Any, Iterator, Optional

from app.config import Settings, resolve_path
from app.dataset import Dataset
from app.gateway import LLMGateway
from app.graph import AppContext, build_graph, run_pipeline
from app.history import RunStore
from app.middleware import Listener, Middleware
from app.qdrant_store import QdrantStore
from app.state import initial_state

_lock = threading.Lock()
_stores: dict[int, QdrantStore] = {}


def get_store(settings: Settings) -> QdrantStore:
    """Process-wide Qdrant store (one per settings object)."""
    with _lock:
        key = id(settings)
        if key not in _stores:
            _stores[key] = QdrantStore(settings)
        return _stores[key]


def get_run_store(settings: Settings) -> RunStore:
    return RunStore(resolve_path(settings.runs_db))


def default_dataset(settings: Settings) -> Dataset:
    return Dataset.from_directory(resolve_path(settings.data_dir))


def stream_analysis(
    question: str,
    dataset: Dataset,
    gateway: LLMGateway,
    store: QdrantStore,
    settings: Settings,
    history: Optional[list[dict[str, Any]]] = None,
    listener: Optional[Listener] = None,
    max_retries: Optional[int] = None,
) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Run the pipeline, yielding (node, update, state) as each agent finishes."""
    ctx = AppContext(settings, gateway, store, dataset, Middleware(listener))
    graph = build_graph(ctx)
    retries = settings.max_retries if max_retries is None else max_retries
    yield from run_pipeline(graph, initial_state(question, retries, history))


def run_analysis(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Blocking variant: returns the final state and adds `elapsed_s`."""
    started = time.perf_counter()
    final: dict[str, Any] = {}
    for _node, _update, acc in stream_analysis(*args, **kwargs):
        final = acc
    final["elapsed_s"] = round(time.perf_counter() - started, 3)
    return final


def history_entry(state: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Compact record of a completed run, usable as follow-up context."""
    df = state.get("result_df")
    if state.get("status") != "complete" or df is None:
        return None
    return {
        "question": state["question"],
        "language": state.get("language", ""),
        "code": state.get("code", ""),
        "summary": f"{len(df)} rows; columns: {', '.join(map(str, df.columns))}",
    }
