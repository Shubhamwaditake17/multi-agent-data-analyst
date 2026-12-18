import pandas as pd
import pytest

from app.agents.viz_agent import CHART_TYPES, build_figure, heuristic_spec, sanitize_spec
from app.flow import flow_dot
from app.insights import highlights

DF = pd.DataFrame({
    "month": ["2024-01", "2024-02", "2024-03"],
    "region": ["EU", "US", "EU"],
    "revenue": [10.0, 20.0, 15.0],
    "profit": [1.0, 4.0, 2.0],
})


def test_sanitize_rejects_unknown_columns():
    assert sanitize_spec({"chart_type": "bar", "x": "nope", "y": ["revenue"]}, DF) is None
    assert sanitize_spec({"chart_type": "bar", "x": "region", "y": ["region"]}, DF) is None
    assert sanitize_spec({"chart_type": "donut", "x": "region", "y": ["revenue"]}, DF) is None


def test_sanitize_normalises():
    spec = sanitize_spec({"chart_type": "BAR", "x": "region", "y": "revenue", "color": "region"}, DF)
    assert spec["y"] == ["revenue"] and spec["color"] is None


@pytest.mark.parametrize("ctype", sorted(CHART_TYPES))
def test_every_chart_type_renders(ctype):
    spec = {"chart_type": ctype, "x": "revenue" if ctype == "histogram" else ("profit" if ctype == "scatter" else "month"), "y": [] if ctype == "histogram" else ["revenue"], "title": "t"}
    spec = sanitize_spec(spec, DF)
    assert spec and build_figure(DF, spec) is not None


def test_heuristics():
    assert heuristic_spec(DF, "monthly trend")["chart_type"] == "line"
    assert heuristic_spec(pd.DataFrame({"v": [1]}), "total")["chart_type"] == "none"
    assert heuristic_spec(pd.DataFrame({"a": [1, 2], "b": [3, 4]}), "x")["chart_type"] == "scatter"


def test_flow_dot_reflects_status():
    steps = [
        {"agent": "Schema Agent", "status": "success"},
        {"agent": "Critic Agent", "status": "retry"},
        {"agent": "Code Agent", "status": "failed"},
    ]
    dot = flow_dot(steps, running="Planner Agent", max_retries=3)
    assert dot.startswith("digraph") and "retry 1/3" in dot and "#2563EB" in dot and "#FEE2E2" in dot


def test_highlights():
    cards = highlights(DF[["region", "revenue"]])
    labels = [c[0] for c in cards]
    assert "Total revenue" in labels and cards[2][2] == "US"
    assert highlights(pd.DataFrame({"x": ["a"]})) == [("Rows returned", "1", "1 columns")]
