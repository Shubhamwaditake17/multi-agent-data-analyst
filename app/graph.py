"""LangGraph pipeline: guardrail → schema → planner → code ⇄ critic → viz → report."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator

from langgraph.graph import END, START, StateGraph

from app.agents import CodeAgent, CriticAgent, PlannerAgent, ReportAgent, SchemaAgent, VizAgent
from app.config import Settings
from app.dataset import Dataset
from app.executor import Executor, make_executor
from app.gateway import LLMGateway
from app.guardrails import validate_question
from app.middleware import FAILED, Middleware
from app.qdrant_store import QdrantStore
from app.state import AnalystState


@dataclass
class AppContext:
    """Per-run dependencies injected into the agents."""

    settings: Settings
    gateway: LLMGateway
    store: QdrantStore
    dataset: Dataset
    middleware: Middleware
    executor: Executor | None = None  # built from settings when omitted


def build_graph(ctx: AppContext):
    """Assemble and compile the analyst state machine."""
    executor = ctx.executor or make_executor(ctx.dataset.tables, ctx.settings)
    columns = ctx.dataset.all_columns()

    def input_guard(state: AnalystState) -> dict[str, Any]:
        verdict = validate_question(
            state["question"], columns, ctx.settings.max_question_chars,
            allow_followup=bool(state.get("history")),
        )
        if verdict.ok:
            return {"status": "running", "_summary": "Passed length, injection and relevance checks"}
        return {"status": "rejected", "error": verdict.reason, "_summary": verdict.reason, "_status": FAILED}

    wrap = ctx.middleware.wrap
    nodes: dict[str, Callable[[dict], dict]] = {
        "input_guard": wrap("Input Guardrail", input_guard),
        "schema": wrap("Schema Agent", SchemaAgent(ctx.store, ctx.dataset)),
        "planner": wrap("Planner Agent", PlannerAgent(ctx.gateway)),
        "code": wrap("Code Agent", CodeAgent(ctx.gateway, executor)),
        "critic": wrap("Critic Agent", CriticAgent(ctx.gateway, ctx.store)),
        "viz": wrap("Viz Agent", VizAgent(ctx.gateway)),
        "report": wrap("Report Agent", ReportAgent(ctx.gateway)),
    }

    def after(next_node: str) -> Callable[[AnalystState], str]:
        """Route to `next_node`, or straight to the report if an agent crashed."""
        return lambda state: "report" if state.get("fatal") else next_node

    def route_guard(state: AnalystState) -> str:
        return "end" if state.get("status") == "rejected" else "schema"

    def route_critic(state: AnalystState) -> str:
        if state.get("fatal"):
            return "report"
        return {"approve": "viz", "retry": "code"}.get(state.get("verdict", ""), "report")

    graph = StateGraph(AnalystState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges("input_guard", route_guard, {"schema": "schema", "end": END})
    graph.add_conditional_edges("schema", after("planner"), {"planner": "planner", "report": "report"})
    graph.add_conditional_edges("planner", after("code"), {"code": "code", "report": "report"})
    graph.add_conditional_edges("code", after("critic"), {"critic": "critic", "report": "report"})
    graph.add_conditional_edges("critic", route_critic, {"viz": "viz", "code": "code", "report": "report"})
    graph.add_conditional_edges("viz", after("report"), {"report": "report"})
    graph.add_edge("report", END)
    return graph.compile()


def run_pipeline(graph: Any, initial: AnalystState) -> Iterator[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Stream the graph, yielding (node, update, accumulated_state) after each node."""
    acc: dict[str, Any] = dict(initial)
    for chunk in graph.stream(initial, stream_mode="updates"):
        for node, update in chunk.items():
            update = update or {}
            for key, value in update.items():
                acc[key] = acc.get(key, []) + list(value) if key == "steps" else value
            yield node, update, acc
