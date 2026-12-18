from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.dataset import Dataset  # noqa: E402
from app.qdrant_store import QdrantStore  # noqa: E402


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        embedding_provider="hash", sandbox_mode="inprocess", max_retries=2,
        runs_db=str(tmp_path / "runs.db"), rate_limit_per_minute=0,
    )


@pytest.fixture
def dataset() -> Dataset:
    sales = pd.DataFrame({
        "order_date": pd.to_datetime(["2024-01-05", "2024-01-20", "2024-02-11", "2024-03-02", "2024-03-15", "2024-03-30"]),
        "region": ["EU", "EU", "US", "US", "EU", "US"],
        "category": ["A", "B", "A", "B", "A", "A"],
        "revenue": [100.0, 250.0, 300.0, 50.0, 120.0, 80.0],
        "profit": [20.0, 40.0, 90.0, 5.0, 30.0, 16.0],
    })
    targets = pd.DataFrame({"region": ["EU", "US"], "target": [400.0, 350.0]})
    return Dataset.from_frames({"sales": sales, "targets": targets})


@pytest.fixture
def store(settings) -> QdrantStore:
    return QdrantStore(settings)
