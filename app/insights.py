"""Deterministic highlight cards computed from a result table."""
from __future__ import annotations

import pandas as pd
from pandas.api import types as pdt

RATIO_WORDS = ("pct", "percent", "avg", "average", "mean", "rate", "margin", "share", "ratio", "growth", "discount")


def _fmt(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs(value) >= 10_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def highlights(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Up to four (label, value, sub) tuples summarising the result."""
    cards: list[tuple[str, str, str]] = [("Rows returned", f"{len(df):,}", f"{df.shape[1]} columns")]
    numeric = [c for c in df.columns if pdt.is_numeric_dtype(df[c]) and not pdt.is_bool_dtype(df[c])]
    labels = [c for c in df.columns if c not in numeric]
    if not numeric:
        return cards
    col = numeric[0]
    series = df[col].dropna()
    if series.empty:
        return cards
    if any(w in str(col).lower() for w in RATIO_WORDS):
        cards.append((f"Mean {col}", _fmt(float(series.mean())), "across rows"))
    elif len(df) > 1:
        cards.append((f"Total {col}", _fmt(float(series.sum())), "sum of all rows"))
    else:
        cards.append((str(col), _fmt(float(series.iloc[0])), "single value"))
    if len(df) > 1:
        top = df.loc[series.idxmax()]
        low = df.loc[series.idxmin()]
        who = lambda r: str(r[labels[0]]) if labels else f"row {r.name}"  # noqa: E731
        cards.append((f"Highest {col}", _fmt(float(top[col])), who(top)))
        cards.append((f"Lowest {col}", _fmt(float(low[col])), who(low)))
    return cards[:4]
