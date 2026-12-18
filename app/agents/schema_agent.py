"""Schema Agent: profiles every table and manages Qdrant schema / query memory."""
from __future__ import annotations

import hashlib
from typing import Any

import pandas as pd
from pandas.api import types as pdt

from app.dataset import Dataset
from app.qdrant_store import QdrantStore
from app.state import AnalystState

MAX_FULL_SCHEMA_COLUMNS = 60


def _classify(series: pd.Series) -> str:
    if pdt.is_bool_dtype(series):
        return "boolean"
    if pdt.is_numeric_dtype(series):
        return "numeric"
    if pdt.is_datetime64_any_dtype(series):
        return "datetime"
    n = max(len(series), 1)
    return "categorical" if series.nunique(dropna=True) <= 25 or series.nunique() / n < 0.05 else "text"


def profile_table(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """JSON-friendly profile of one table."""
    columns = []
    for col in df.columns:
        s = df[col]
        kind = _classify(s)
        info: dict[str, Any] = {
            "name": str(col), "dtype": str(s.dtype), "kind": kind,
            "nulls": int(s.isna().sum()), "unique": int(s.nunique(dropna=True)),
        }
        if kind == "numeric" and s.notna().any():
            info.update(min=float(s.min()), max=float(s.max()), mean=round(float(s.mean()), 3))
        elif kind == "datetime" and s.notna().any():
            info.update(min=str(s.min().date()), max=str(s.max().date()))
        else:
            info["top_values"] = [str(v) for v in s.value_counts().head(6).index]
        columns.append(info)
    return {"name": name, "rows": int(len(df)), "columns": columns}


def profile_dataset(dataset: Dataset) -> dict[str, Any]:
    tables = [profile_table(df, name) for name, df in dataset.tables.items()]
    fingerprint = "|".join(
        f"{t['name']}:{t['rows']}:" + ",".join(f"{c['name']}:{c['dtype']}" for c in t["columns"]) for t in tables
    )
    return {
        "tables": tables,
        "join_hints": dataset.join_hints(),
        "dataset_id": hashlib.md5(fingerprint.encode()).hexdigest()[:12],
    }


def describe_column(col: dict[str, Any]) -> str:
    """One-line human/LLM readable column description."""
    base = f"{col['name']} ({col['kind']}, {col['dtype']})"
    if col["kind"] == "numeric" and "min" in col:
        return f"{base}: range {col['min']:g} to {col['max']:g}, mean {col['mean']:g}"
    if col["kind"] == "datetime" and "min" in col:
        return f"{base}: {col['min']} to {col['max']}"
    return f"{base}: {col['unique']} unique, e.g. {', '.join(col.get('top_values', [])[:5])}"


class SchemaAgent:
    """Profiles the data, indexes it in Qdrant and retrieves relevant context."""

    name = "Schema Agent"

    def __init__(self, store: QdrantStore, dataset: Dataset) -> None:
        self.store, self.dataset = store, dataset

    def __call__(self, state: AnalystState) -> dict[str, Any]:
        question = state["question"]
        profile = profile_dataset(self.dataset)
        dataset_id = profile["dataset_id"]

        docs = [
            {
                "key": f"{t['name']}.{c['name']}",
                "table": t["name"],
                "column": c["name"],
                "description": describe_column(c),
                "text": f"table {t['name']} column {c['name']} {c['kind']} {describe_column(c)}",
            }
            for t in profile["tables"]
            for c in t["columns"]
        ]
        indexed = self.store.index_schema(dataset_id, docs)
        hits = self.store.search_schema(dataset_id, question, k=8)
        past = self.store.search_queries(dataset_id, question, k=2)

        total_cols = len(docs)
        blocks = ["Tables (DuckDB tables; in Python each table is a DataFrame with the same name, `df` = first table):"]
        for t in profile["tables"]:
            blocks.append(f"Table `{t['name']}` — {t['rows']:,} rows")
            if total_cols <= MAX_FULL_SCHEMA_COLUMNS:
                cols = [describe_column(c) for c in t["columns"]]
            else:
                cols = [h["description"] for h in hits if h["table"] == t["name"]][:20]
            blocks.extend(f"- {c}" for c in cols)
        if profile["join_hints"]:
            blocks.append("Likely join keys: " + "; ".join(profile["join_hints"]))
        if hits:
            blocks.append("Most relevant columns: " + ", ".join(f"{h['table']}.{h['column']}" for h in hits[:5]))

        n_cols = total_cols
        return {
            "dataset_id": dataset_id,
            "schema_profile": profile,
            "schema_context": "\n".join(blocks),
            "rag": {
                "columns": hits, "queries": past, "indexed": indexed,
                "qdrant_mode": self.store.mode, "embedder": self.store.embedder.name,
            },
            "_summary": (
                f"Profiled {len(profile['tables'])} table(s), {self.dataset.total_rows:,} rows × {n_cols} columns; "
                f"indexed {indexed} docs in Qdrant ({self.store.embedder.name}); "
                f"retrieved {len(hits)} columns, {len(past)} verified queries"
            ),
        }
