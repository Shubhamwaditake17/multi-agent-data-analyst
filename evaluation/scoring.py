"""Order-insensitive comparison of a pipeline result against a reference table."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from pandas.api import types as pdt

DATE_WORDS = ("date", "month", "quarter", "year", "week", "period", "day")


@dataclass
class Match:
    ok: bool
    reason: str = ""


def _numeric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pdt.is_numeric_dtype(df[c]) and not pdt.is_bool_dtype(df[c])]


def results_match(expected: pd.DataFrame, actual: Optional[pd.DataFrame], rtol: float = 0.02) -> Match:
    """True when every reference numeric column (and non-date label column) appears in `actual`."""
    if actual is None or actual.empty:
        return Match(False, "no result")
    if len(expected) != len(actual):
        return Match(False, f"row count {len(actual)} != expected {len(expected)}")

    actual_num = _numeric_cols(actual)
    for col in _numeric_cols(expected):
        want = np.sort(expected[col].astype(float).to_numpy())
        found = any(
            np.allclose(want, np.sort(actual[a].astype(float).to_numpy()), rtol=rtol, atol=0.02, equal_nan=True)
            for a in actual_num
        )
        if not found:
            return Match(False, f"no column matches expected values of '{col}'")

    for col in expected.columns:
        if col in _numeric_cols(expected) or any(w in str(col).lower() for w in DATE_WORDS):
            continue
        want_labels = {str(v).strip().lower() for v in expected[col]}
        if not any(want_labels <= {str(v).strip().lower() for v in actual[a]} for a in actual.columns):
            return Match(False, f"labels of '{col}' not found")
    return Match(True)
