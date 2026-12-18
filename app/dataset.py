"""Multi-table dataset container and CSV loading."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def sanitize_table_name(filename: str) -> str:
    """`sample_sales.csv` -> `sales`; always a valid SQL / Python identifier."""
    stem = re.sub(r"^sample_", "", Path(filename).stem.lower())
    name = re.sub(r"[^a-z0-9]+", "_", stem).strip("_") or "table"
    return f"t_{name}" if name[0].isdigit() else name


def load_csv(source: Any) -> pd.DataFrame:
    """Read a CSV (path or file-like) and parse obvious date columns."""
    df = pd.read_csv(source)
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) and any(k in str(col).lower() for k in ("date", "time", "timestamp")):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() >= 0.8:
                df[col] = parsed
    return df


@dataclass
class Dataset:
    """One or more named tables the agents can query and join."""

    tables: dict[str, pd.DataFrame]
    label: str = "dataset"
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.tables:
            raise ValueError("A dataset needs at least one table.")

    @property
    def primary(self) -> str:
        return next(iter(self.tables))

    @property
    def total_rows(self) -> int:
        return sum(len(df) for df in self.tables.values())

    def all_columns(self) -> list[str]:
        """Every column name plus table names (used by the relevance guardrail)."""
        cols = list(self.tables)
        for df in self.tables.values():
            cols.extend(str(c) for c in df.columns)
        return cols

    def join_hints(self) -> list[str]:
        """Columns that appear in more than one table (likely join keys)."""
        seen: dict[str, list[str]] = {}
        for name, df in self.tables.items():
            for col in df.columns:
                seen.setdefault(str(col), []).append(name)
        return [f"{col} ({', '.join(t)})" for col, t in seen.items() if len(t) > 1]

    @classmethod
    def from_frames(cls, frames: dict[str, pd.DataFrame], label: str = "dataset") -> "Dataset":
        return cls(dict(frames), label)

    @classmethod
    def from_directory(cls, directory: Path) -> "Dataset":
        files = sorted(Path(directory).glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found in {directory}")
        return cls._from_named(((f.name, load_csv(f)) for f in files), label=f"{Path(directory).name}/")

    @classmethod
    def from_uploads(cls, files: Iterable[tuple[str, bytes]]) -> "Dataset":
        items = [(name, load_csv(io.BytesIO(data))) for name, data in files]
        return cls._from_named(items, label=", ".join(n for n, _ in items))

    @classmethod
    def _from_named(cls, items: Iterable[tuple[str, pd.DataFrame]], label: str) -> "Dataset":
        tables: dict[str, pd.DataFrame] = {}
        for filename, df in items:
            base = name = sanitize_table_name(filename)
            i = 2
            while name in tables:
                name, i = f"{base}_{i}", i + 1
            tables[name] = df
        return cls(tables, label)
