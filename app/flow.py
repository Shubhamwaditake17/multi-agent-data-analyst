"""Graphviz DOT for the live pipeline diagram (pure function, easy to test)."""
from __future__ import annotations

from typing import Optional

NODES = [
    ("guard", "Input Guardrail", "Input\\nGuardrail"),
    ("schema", "Schema Agent", "Schema Agent\\nprofile + Qdrant"),
    ("planner", "Planner Agent", "Planner Agent\\nanalysis plan"),
    ("code", "Code Agent", "Code Agent\\nSQL / pandas"),
    ("critic", "Critic Agent", "Critic Agent\\naudit + retry"),
    ("viz", "Viz Agent", "Viz Agent\\nPlotly chart"),
    ("report", "Report Agent", "Report Agent\\nexecutive summary"),
]

STYLE = {
    "pending": ('#FFFFFF', '#CBD5E1', '#475569', "1"),
    "running": ('#2563EB', '#1D4ED8', '#FFFFFF', "2.5"),
    "success": ('#DBEAFE', '#2563EB', '#1E3A8A', "1.5"),
    "retry": ('#FEF3C7', '#F59E0B', '#92400E', "1.5"),
    "failed": ('#FEE2E2', '#DC2626', '#991B1B', "1.5"),
    "skipped": ('#F1F5F9', '#CBD5E1', '#64748B', "1"),
}


def flow_dot(steps: Optional[list[dict]] = None, running: Optional[str] = None, max_retries: int = 2) -> str:
    """Build a DOT graph; node colours reflect each agent's latest status."""
    steps = steps or []
    latest: dict[str, str] = {}
    for rec in steps:
        latest[rec["agent"]] = rec["status"]
    retries = sum(1 for r in steps if r["agent"] == "Critic Agent" and r["status"] == "retry")

    lines = [
        "digraph pipeline {",
        '  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.45; pad=0.2;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, margin="0.16,0.09"];',
        '  edge [color="#94A3B8", arrowsize=0.7, fontname="Helvetica", fontsize=9];',
    ]
    for key, agent, label in NODES:
        status = "running" if running == agent else latest.get(agent, "pending")
        fill, border, font, width = STYLE.get(status, STYLE["pending"])
        lines.append(
            f'  {key} [label="{label}", fillcolor="{fill}", color="{border}", fontcolor="{font}", penwidth={width}];'
        )
    lines += [
        '  qdrant [label="Qdrant\\nvector memory", shape=cylinder, fillcolor="#F8FAFC", color="#93C5FD", fontcolor="#1E3A8A"];',
        '  duck [label="DuckDB\\nsandbox", shape=cylinder, fillcolor="#F8FAFC", color="#93C5FD", fontcolor="#1E3A8A"];',
        "  guard -> schema -> planner -> code -> critic -> viz -> report;",
        f'  critic -> code [label="retry {retries}/{max_retries}", style=dashed, color="#F59E0B", fontcolor="#B45309", constraint=false];',
        '  schema -> qdrant [dir=both, style=dotted];',
        '  critic -> qdrant [style=dotted, label="save"];',
        '  code -> duck [dir=both, style=dotted];',
        "}",
    ]
    return "\n".join(lines)
