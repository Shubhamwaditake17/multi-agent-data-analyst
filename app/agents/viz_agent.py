"""Viz Agent: designs a chart specification and renders it with Plotly."""
from __future__ import annotations

import re
from typing import Any, Optional

import pandas as pd
import plotly.express as px
from pandas.api import types as pdt

from app.gateway import GatewayAuthError, GatewayError, LLMGateway
from app.schemas import ChartSpec
from app.state import AnalystState
from app.theme import BLUE_SEQUENCE, style_figure

CHART_TYPES = {"bar", "line", "scatter", "pie", "histogram", "area", "box"}
TIME_WORDS = ("date", "month", "year", "week", "quarter", "day", "period")

SYSTEM = """You are the Viz Agent of a data analysis team. Choose the best chart for the result table.
Chart types: bar (compare categories), line (trends over time), scatter (relationship of two
numeric columns), pie (share of a whole, <= 8 slices), histogram (distribution of one numeric
column), none (a chart would not help, e.g. a single value).
Use only existing column names. Reply with JSON only:
{"chart_type": "bar|line|scatter|pie|histogram|area|box|none", "x": "<col>", "y": "<numeric col or list of numeric cols, omit for histogram>",
 "color": "<optional categorical col>", "title": "<short title>"}"""


def _numeric(df: pd.DataFrame, col: Any) -> bool:
    return col in df.columns and pdt.is_numeric_dtype(df[col]) and not pdt.is_bool_dtype(df[col])


def heuristic_spec(df: pd.DataFrame, question: str) -> dict[str, Any]:
    """Rule-based fallback when the LLM spec is missing or invalid."""
    num = [c for c in df.columns if _numeric(df, c)]
    dt = [c for c in df.columns if pdt.is_datetime64_any_dtype(df[c])]
    cat = [c for c in df.columns if c not in num and c not in dt]
    title = question[:80]
    if dt and num:
        return {"chart_type": "line", "x": dt[0], "y": num[:3], "title": title}
    if cat and num:
        if any(w in str(cat[0]).lower() for w in TIME_WORDS):
            return {"chart_type": "line", "x": cat[0], "y": num[:3], "title": title}
        if len(df) <= 8 and re.search(r"share|proportion|percent|mix|breakdown", question, re.I):
            return {"chart_type": "pie", "x": cat[0], "y": [num[0]], "title": title}
        return {"chart_type": "bar", "x": cat[0], "y": num[:3], "title": title}
    if len(num) >= 2:
        return {"chart_type": "scatter", "x": num[0], "y": [num[1]], "title": title}
    if len(num) == 1 and len(df) > 1:
        return {"chart_type": "histogram", "x": num[0], "y": [], "title": title}
    return {"chart_type": "none", "title": title}


def sanitize_spec(spec: dict[str, Any], df: pd.DataFrame) -> Optional[dict[str, Any]]:
    """Validate an LLM chart spec against the real columns; None if unusable."""
    ctype = str(spec.get("chart_type", "")).lower()
    title = str(spec.get("title", "")).strip()
    if ctype == "none":
        return {"chart_type": "none", "title": title}
    if ctype not in CHART_TYPES:
        return None
    x = spec.get("x")
    if x not in df.columns:
        return None
    y = spec.get("y")
    ys = y if isinstance(y, list) else ([y] if y else [])
    ys = [c for c in ys if _numeric(df, c)]
    if ctype == "histogram":
        if not _numeric(df, x):
            return None
        ys = []
    elif not ys or (ctype == "scatter" and not _numeric(df, x)):
        return None
    if ctype == "pie":
        ys = ys[:1]
    color = spec.get("color")
    if color not in df.columns or color == x or len(ys) > 1:
        color = None
    return {"chart_type": ctype, "x": x, "y": ys, "color": color, "title": title}


def build_figure(df: pd.DataFrame, spec: dict[str, Any]):
    """Render a validated spec as an interactive Plotly figure."""
    ctype, x, ys, color = spec["chart_type"], spec.get("x"), spec.get("y", []), spec.get("color")
    y = ys[0] if len(ys) == 1 else (ys or None)
    title = spec.get("title") or None
    colors = dict(color_discrete_sequence=BLUE_SEQUENCE)

    if ctype == "bar":
        fig = px.bar(df.head(30), x=x, y=y, color=color, title=title, barmode="group", text_auto=".3s", **colors)
        fig.update_xaxes(tickangle=-25)
    elif ctype == "line":
        data = df.sort_values(x)
        fig = px.line(data, x=x, y=y, color=color, title=title, markers=True, **colors)
    elif ctype == "area":
        fig = px.area(df.sort_values(x), x=x, y=y, color=color, title=title, **colors)
    elif ctype == "box":
        fig = px.box(df, x=x, y=y, color=color, title=title, **colors)
    elif ctype == "scatter":
        fig = px.scatter(df, x=x, y=y, color=color, title=title, **colors)
    elif ctype == "pie":
        fig = px.pie(df.head(10), names=x, values=ys[0], title=title, hole=0.45, color_discrete_sequence=BLUE_SEQUENCE)
    else:
        fig = px.histogram(df, x=x, nbins=20, title=title, **colors)
    return style_figure(fig)


class VizAgent:
    name = "Viz Agent"

    def __init__(self, gateway: LLMGateway) -> None:
        self.gateway = gateway

    def __call__(self, state: AnalystState) -> dict[str, Any]:
        df: pd.DataFrame = state["result_df"]
        spec: Optional[dict[str, Any]] = None
        source = "LLM spec"
        user = (
            f"Question: {state['question']}\nColumns and dtypes: {dict(df.dtypes.astype(str))}\n"
            f"Rows: {len(df)}\nFirst rows:\n{df.head(8).to_csv(index=False)}"
        )
        try:
            spec = sanitize_spec(self.gateway.complete_model(SYSTEM, user, ChartSpec).model_dump(), df)
        except GatewayAuthError:
            raise
        except GatewayError:
            spec = None
        if spec is None:
            spec, source = sanitize_spec(heuristic_spec(df, state["question"]), df) or {"chart_type": "none", "title": ""}, "heuristic"
        if spec["chart_type"] == "none":
            return {"chart_spec": spec, "figure": None, "_summary": "No chart needed for this result"}
        fig = build_figure(df, spec)
        yinfo = ", ".join(spec.get("y", [])) or "—"
        return {
            "chart_spec": spec,
            "figure": fig,
            "_summary": f"Rendered Plotly {spec['chart_type']} chart (x={spec['x']}, y={yinfo}) via {source}",
        }
