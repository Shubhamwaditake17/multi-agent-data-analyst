"""Streamlit front-end for the Multi-Agent Data Analyst."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.agents.viz_agent import CHART_TYPES, build_figure, sanitize_spec
from app.config import ROOT_DIR, get_settings
from app.dataset import Dataset
from app.flow import flow_dot
from app.gateway import PROVIDERS, GatewayError, LLMGateway
from app.insights import highlights
from app.logging_config import configure_logging
from app.services import default_dataset, get_run_store, get_store, history_entry, stream_analysis
from app.theme import agent_card, chips, inject_css, kpi_card, step_card, style_figure

try:  # lets graph worker threads update the Streamlit UI
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
except ImportError:  # pragma: no cover
    add_script_run_ctx = get_script_run_ctx = None

QUICK_PROMPTS = [
    "Show the monthly revenue trend",
    "Top 5 products by total profit",
    "Revenue share by region",
    "Compare 2025 revenue with the target by region",
    "Average discount by product category",
    "Which region and category combos beat their 2025 target?",
]
RESULTS_DIR = ROOT_DIR / "evaluation" / "results"

st.set_page_config(page_title="Multi-Agent Data Analyst", page_icon="📊", layout="wide")
inject_css()
settings = get_settings()
configure_logging(settings.log_format)


# --------------------------------------------------------------------------
# Optional password gate (for public demos)
# --------------------------------------------------------------------------
if settings.app_password and not st.session_state.get("authed"):
    st.markdown('<div class="banner"><h1>Multi-Agent Data Analyst</h1><p>Enter the access password to continue.</p></div>', unsafe_allow_html=True)
    pw = st.text_input("Password", type="password")
    if st.button("Sign in", type="primary"):
        if pw == settings.app_password:
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()


# --------------------------------------------------------------------------
# Cached resources
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model and Qdrant…")
def shared_store():
    return get_store(settings)


@st.cache_resource(show_spinner=False)
def shared_runs():
    return get_run_store(settings)


@st.cache_data(show_spinner=False)
def load_default() -> Dataset:
    return default_dataset(settings)


@st.cache_data(show_spinner=False)
def load_uploads(files: tuple) -> Dataset:
    return Dataset.from_uploads(files)


def set_question(text: str) -> None:
    st.session_state["question"] = text


def load_run(run_id: int) -> None:
    data = shared_runs().get(run_id)
    if not data:
        return
    df = data["result_df"]
    spec = data["chart_spec"]
    fig = None
    if df is not None and spec and spec.get("chart_type") not in (None, "none"):
        try:
            fig = build_figure(df, spec)
        except Exception:
            fig = None
    state = {
        "question": data["question"], "status": data["status"], "report": data["report"],
        "code": data["code"], "language": data["language"], "result_df": df, "chart_spec": spec,
        "figure": fig, "steps": data["steps"], "retries": data["retries"], "max_retries": settings.max_retries,
    }
    st.session_state["last_run"] = {"state": state, "question": data["question"], "elapsed": data["duration_s"], "run_id": run_id}
    st.session_state["question"] = data["question"]


st.session_state.setdefault("question", "")
st.session_state.setdefault("chat", [])
st.session_state.setdefault("n_queries", 0)

try:
    store = shared_store()
except Exception as exc:  # pragma: no cover
    st.error(f"Could not initialise the vector store: {exc}")
    st.stop()
runs = shared_runs()

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="dot">A</div><div><div class="name">Analyst</div>'
        '<div class="sub">Multi-agent data analysis</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("##### Model")
    providers = list(PROVIDERS)
    provider = st.selectbox(
        "Provider", providers,
        index=providers.index(settings.llm_provider) if settings.llm_provider in providers else 0,
        format_func=PROVIDERS.get,
    )
    default_model = settings.gemini_model if provider == "gemini" else settings.groq_model
    model = st.text_input("Model", value=default_model, key=f"model_{provider}")
    api_key = st.text_input("API key (overrides .env)", type="password", key=f"key_{provider}")

    st.markdown("##### Data")
    uploads = st.file_uploader("Upload one or more CSVs (they become joinable tables)", type=["csv"], accept_multiple_files=True)

    st.markdown("##### Options")
    use_history = st.toggle("Follow-up mode", value=True, help="Send previous questions and code as context.")
    max_retries = st.slider("Critic retry budget", 0, 4, settings.max_retries)

    st.markdown("##### Quick prompts")
    for i, prompt in enumerate(QUICK_PROMPTS):
        st.button(prompt, key=f"qp{i}", on_click=set_question, args=(prompt,))

    hist_ph = st.empty()


def render_history(suffix: str = "a") -> None:
    recent = runs.list(8)
    if recent:
        st.markdown("##### Recent runs")
        for r in recent:
            icon = "✓" if r["status"] == "complete" else "✕"
            st.button(f"{icon} {r['question'][:34]}", key=f"hist{r['id']}_{suffix}", on_click=load_run, args=(r["id"],))


with hist_ph.container():
    render_history("a")

if uploads:
    dataset = load_uploads(tuple((f.name, f.getvalue()) for f in uploads))
else:
    dataset = load_default()

with st.sidebar:
    st.markdown(
        '<div class="pill-row">' + chips([f"Qdrant: {store.mode}", store.embedder.name, f"sandbox: {settings.sandbox_mode}"]) + "</div>",
        unsafe_allow_html=True,
    )
    if store.warning:
        st.warning(store.warning)

# --------------------------------------------------------------------------
# Header + dataset KPIs
# --------------------------------------------------------------------------
st.markdown(
    '<div class="banner"><h1>Multi-Agent Data Analyst</h1>'
    "<p>Ask a question in plain English. Six specialised agents plan, query, verify, visualise and report — "
    "and you can watch every step, token and retry as it happens.</p></div>",
    unsafe_allow_html=True,
)
all_numeric = sum(df.select_dtypes("number").shape[1] for df in dataset.tables.values())
missing_pct = sum(df.isna().sum().sum() for df in dataset.tables.values()) / max(1, sum(df.size for df in dataset.tables.values())) * 100
for col, (label, value, sub) in zip(
    st.columns(4),
    [
        ("Tables", f"{len(dataset.tables)}", ", ".join(dataset.tables)),
        ("Rows", f"{dataset.total_rows:,}", "across all tables"),
        ("Numeric columns", f"{all_numeric}", "measures"),
        ("Missing values", f"{missing_pct:.1f}%", "across all cells"),
    ],
):
    col.markdown(kpi_card(label, value, sub), unsafe_allow_html=True)

st.write("")
st.text_area("Your question", key="question", height=90, placeholder="e.g. Which regions beat their 2025 revenue target, and by how much?")
run_clicked = st.button("Run analysis", type="primary")


# --------------------------------------------------------------------------
# Pipeline execution with live flow diagram
# --------------------------------------------------------------------------
def execute_pipeline(question: str, gateway: LLMGateway) -> None:
    history = st.session_state["chat"] if use_history else []
    ctx = get_script_run_ctx() if get_script_run_ctx else None
    box = st.status("Starting pipeline…", expanded=True)
    with box:
        flow_ph = st.empty()
        feed = st.container()
    live_steps: list[dict[str, Any]] = []

    def draw(running: str | None = None) -> None:
        flow_ph.graphviz_chart(flow_dot(live_steps, running, max_retries))

    def listener(event: str, agent: str, _rec: dict | None) -> None:
        if event == "start":
            if ctx is not None:
                add_script_run_ctx(threading.current_thread(), ctx)
            box.update(label=f"Running {agent}…")
            draw(agent)

    draw()
    started = time.perf_counter()
    final: dict[str, Any] = {}
    try:
        for _node, update, acc in stream_analysis(
            question, dataset, gateway, store, settings, history=history, listener=listener, max_retries=max_retries
        ):
            for rec in update.get("steps", []):
                live_steps.append(rec)
                feed.markdown(step_card(rec), unsafe_allow_html=True)
            draw()
            final = acc
    except GatewayError as exc:
        box.update(label="Pipeline stopped", state="error")
        st.error(str(exc))
        return
    elapsed = time.perf_counter() - started
    ok = final.get("status") == "complete"
    box.update(label=f"Pipeline complete in {elapsed:.1f}s" if ok else "Pipeline finished with issues", state="complete" if ok else "error", expanded=False)
    run_id = runs.save(final, elapsed, gateway.provider, gateway.model)
    entry = history_entry(final)
    if entry:
        st.session_state["chat"] = (st.session_state["chat"] + [entry])[-6:]
    st.session_state["n_queries"] += 1
    st.session_state["last_run"] = {"state": final, "question": question, "elapsed": elapsed, "run_id": run_id}
    with hist_ph.container():
        render_history("b")


if run_clicked:
    question = st.session_state["question"].strip()
    gateway = LLMGateway(settings, provider, model.strip() or None, api_key.strip() or None)
    limit = settings.max_queries_per_session
    if not question:
        st.warning("Please enter a question first.")
    elif not gateway.has_key:
        st.error(f"No API key found for {PROVIDERS[provider]}. Add it to `.env` or paste it in the sidebar.")
    elif limit and st.session_state["n_queries"] >= limit:
        st.warning(f"Session limit of {limit} analyses reached. Reload the page to start a new session.")
    else:
        execute_pipeline(question, gateway)


# --------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------
def tab_analysis(run: dict | None) -> None:
    if not run:
        st.info("Run an analysis to see the report, chart and highlights here.")
        return
    state, rid = run["state"], run.get("run_id", "live")
    df = state.get("result_df")
    if state.get("status") == "rejected":
        st.warning(f"Input guardrail: {state.get('error', 'Question rejected.')}")
    for col, (label, value, sub) in zip(
        st.columns(4),
        [
            ("Pipeline time", f"{run['elapsed']:.1f}s", "end to end"),
            ("Agent steps", f"{len(state.get('steps', []))}", "including guardrail"),
            ("Retries", f"{state.get('retries', 0)}", f"budget {state.get('max_retries', settings.max_retries)}"),
            ("Tokens", f"{sum(s.get('tokens_in', 0) + s.get('tokens_out', 0) for s in state.get('steps', [])):,}", "in + out, all agents"),
        ],
    ):
        col.markdown(kpi_card(label, value, sub), unsafe_allow_html=True)
    st.write("")
    if state.get("report"):
        st.markdown(f'<div class="card">\n\n{state["report"]}\n\n</div>', unsafe_allow_html=True)
        if state.get("caveat"):
            st.info(state["caveat"])
    if df is None:
        return
    st.write("")
    for col, (label, value, sub) in zip(st.columns(4), highlights(df)):
        col.markdown(kpi_card(label, value, sub), unsafe_allow_html=True)
    st.write("")
    chart_ph = st.empty()
    fig = state.get("figure")
    with st.expander("Customize chart (no LLM call)"):
        spec = state.get("chart_spec") or {}
        types = sorted(CHART_TYPES)
        c1, c2, c3 = st.columns(3)
        ctype = c1.selectbox("Chart type", types, index=types.index(spec["chart_type"]) if spec.get("chart_type") in types else 0, key=f"cc_t_{rid}")
        cols = [str(c) for c in df.columns]
        x = c2.selectbox("X axis", cols, index=cols.index(spec["x"]) if spec.get("x") in cols else 0, key=f"cc_x_{rid}")
        numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
        ys = c3.multiselect("Y axis", numeric, default=[y for y in spec.get("y", []) if y in numeric], key=f"cc_y_{rid}")
        if (ctype, x, ys) != (spec.get("chart_type"), spec.get("x"), spec.get("y", [])):
            custom = sanitize_spec({"chart_type": ctype, "x": x, "y": ys, "title": spec.get("title", "")}, df)
            if custom:
                fig = build_figure(df, custom)
            else:
                st.warning("That combination can't be drawn (check that Y is numeric and X fits the chart type).")
    if fig is not None:
        chart_ph.plotly_chart(fig, key=f"chart_{rid}")
    with st.expander("Result table", expanded=fig is None):
        st.dataframe(df)
    d1, d2, d3, _ = st.columns([1, 1, 1, 2])
    d1.download_button("Download CSV", df.to_csv(index=False), "analysis_result.csv", "text/csv", key=f"dl1_{rid}")
    d2.download_button("Download report", state.get("report", ""), "analysis_report.md", "text/markdown", key=f"dl2_{rid}")
    if fig is not None:
        d3.download_button("Download chart", fig.to_html(include_plotlyjs="cdn"), "chart.html", "text/html", key=f"dl3_{rid}")


def tab_flow(run: dict | None) -> None:
    if not run:
        st.info("The pipeline diagram and step timeline appear after a run.")
        return
    state, rid = run["state"], run.get("run_id", "live")
    steps = state.get("steps", [])
    st.graphviz_chart(flow_dot(steps, None, state.get("max_retries", max_retries)))
    left, right = st.columns([3, 2])
    with left:
        for rec in steps:
            st.markdown(step_card(rec), unsafe_allow_html=True)
    with right:
        if steps:
            t = pd.DataFrame(steps)
            t["label"] = t["index"].astype(str).str.zfill(2) + " " + t["agent"]
            fig = px.bar(
                t, x="duration_s", y="label", orientation="h", color="status", title="Time per step (s)",
                color_discrete_map={"success": "#2563EB", "retry": "#F59E0B", "failed": "#DC2626", "skipped": "#94A3B8"},
            )
            fig.update_yaxes(autorange="reversed", title=None)
            fig.update_xaxes(title=None)
            st.plotly_chart(style_figure(fig), key=f"dur_{rid}")
            llm = t[t["llm_calls"] > 0][["agent", "llm_calls", "tokens_in", "tokens_out", "llm_ms"]] if "llm_calls" in t else pd.DataFrame()
            if not llm.empty:
                st.markdown("**LLM usage per agent**")
                st.dataframe(llm, hide_index=True)


def tab_code(run: dict | None) -> None:
    if not run:
        st.info("The plan and generated code appear after a run.")
        return
    state = run["state"]
    if state.get("intent"):
        st.markdown("**Plan**")
        st.caption(state["intent"])
    for i, step in enumerate(state.get("plan", []), 1):
        st.markdown(f"{i}. {step}")
    if state.get("code"):
        st.markdown(f"**Final code** · {state.get('language', '').upper()}")
        if state.get("code_explanation"):
            st.caption(state["code_explanation"])
        st.code(state["code"], language=state.get("language", "sql") or "sql")
    if state.get("critic_feedback"):
        st.markdown("**Critic feedback**")
        st.write(state["critic_feedback"])
    if state.get("history"):
        with st.expander("Conversation context sent to the agents"):
            st.json(state["history"])
    if state.get("chart_spec"):
        with st.expander("Chart specification"):
            st.json(state["chart_spec"])


def tab_rag(run: dict | None) -> None:
    rag = (run or {}).get("state", {}).get("rag")
    if not rag:
        st.info("Retrieval details appear after a run.")
        return
    st.markdown(chips([f"Qdrant: {rag['qdrant_mode']}", f"embedder: {rag.get('embedder', '?')}", f"{rag['indexed']} schema docs indexed"], blue=True), unsafe_allow_html=True)
    st.markdown("**Retrieved columns (semantic match)**")
    if rag["columns"]:
        hits = pd.DataFrame(rag["columns"])
        hits["column_ref"] = hits["table"] + "." + hits["column"]
        fig = px.bar(hits.sort_values("score"), x="score", y="column_ref", orientation="h", title="Similarity to your question")
        fig.update_yaxes(title=None)
        st.plotly_chart(style_figure(fig), key=f"rag_{run.get('run_id', 'live')}")
    st.markdown("**Verified past queries**")
    if rag["queries"]:
        for q in rag["queries"]:
            with st.expander(f"{q['question']}  ·  similarity {q['score']}"):
                st.code(q["code"], language=q["language"])
    else:
        st.caption("None yet. Approved queries are saved here and reused for similar questions.")
    with st.expander("Schema context sent to the agents"):
        st.text(run["state"].get("schema_context", ""))


def tab_data() -> None:
    name = st.selectbox("Table", list(dataset.tables), key="explore_table")
    df = dataset.tables[name]
    st.caption(f"{len(df):,} rows × {df.shape[1]} columns")
    st.dataframe(df.head(100))
    c1, c2 = st.columns(2)
    miss = (df.isna().mean() * 100).round(2).reset_index()
    miss.columns = ["column", "missing_pct"]
    c1.plotly_chart(style_figure(px.bar(miss, x="column", y="missing_pct", title="Missing values (%)")), key="miss")
    numeric = df.select_dtypes("number").columns.tolist()
    if numeric:
        col = c2.selectbox("Distribution of", numeric, key="explore_col")
        c2.plotly_chart(style_figure(px.histogram(df, x=col, nbins=30, title=f"Distribution of {col}")), key="dist")
    if len(numeric) >= 2:
        corr = df[numeric].corr().round(2)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale="Blues", title="Correlation matrix", aspect="auto")
        st.plotly_chart(style_figure(fig), key="corr")
    if dataset.join_hints():
        st.markdown("**Likely join keys:** " + chips(dataset.join_hints(), blue=True), unsafe_allow_html=True)


def tab_observability() -> None:
    m = runs.metrics()
    if m.empty:
        st.info("No runs recorded yet. Every analysis is logged to SQLite and summarised here.")
        return
    m["tokens"] = m["tokens_in"] + m["tokens_out"]
    ok = (m["status"] == "complete").mean() * 100
    for col, (label, value, sub) in zip(
        st.columns(4),
        [
            ("Total runs", f"{len(m)}", "all time"),
            ("Success rate", f"{ok:.0f}%", "status = complete"),
            ("Avg latency", f"{m['duration_s'].mean():.1f}s", f"p95 {m['duration_s'].quantile(0.95):.1f}s"),
            ("Total tokens", f"{int(m['tokens'].sum()):,}", "in + out"),
        ],
    ):
        col.markdown(kpi_card(label, value, sub), unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns(2)
    c1.plotly_chart(style_figure(px.line(m, x="id", y="duration_s", markers=True, title="Latency per run (s)")), key="obs1")
    c2.plotly_chart(style_figure(px.bar(m, x="id", y="tokens", title="Tokens per run")), key="obs2")
    c3, c4 = st.columns(2)
    counts = m["status"].value_counts().reset_index()
    counts.columns = ["status", "runs"]
    c3.plotly_chart(style_figure(px.pie(counts, names="status", values="runs", hole=0.5, title="Run outcomes")), key="obs3")
    c4.plotly_chart(style_figure(px.histogram(m, x="retries", title="Critic retries per run")), key="obs4")
    st.markdown("**Recent runs**")
    st.dataframe(m.sort_values("id", ascending=False).head(20).drop(columns=["tokens"]), hide_index=True)


def tab_eval() -> None:
    from evaluation.cases import CASES

    main_file, base_file = RESULTS_DIR / "latest.json", RESULTS_DIR / "latest_no_retry.json"
    if not main_file.exists():
        st.info("No evaluation results yet. Generate them with the command below, then commit `evaluation/results/`.")
        st.code("python -m evaluation.run --provider groq --compare-no-retry --sleep 2", language="bash")
        st.markdown(f"**{len(CASES)} benchmark questions** with reference SQL as ground truth:")
        st.dataframe(pd.DataFrame([{"id": c.id, "difficulty": c.difficulty, "question": c.question} for c in CASES]), hide_index=True)
        return
    rep = json.loads(main_file.read_text())
    base = json.loads(base_file.read_text()) if base_file.exists() else None
    st.caption(f"Run at {rep['created_at']} · {rep['n_cases']} cases · retry budget {rep['max_retries']}")
    for col, (label, value, sub) in zip(
        st.columns(4),
        [
            ("Answer accuracy", f"{rep['accuracy_pct']}%", "matches reference SQL"),
            ("Execution success", f"{rep['execution_success_pct']}%", "produced a result"),
            ("Avg latency", f"{rep['avg_latency_s']}s", f"avg retries {rep['avg_retries']}"),
            ("Tokens", f"{rep['total_tokens']:,}", "whole benchmark"),
        ],
    ):
        col.markdown(kpi_card(label, value, sub), unsafe_allow_html=True)
    rows = [{"difficulty": d, "accuracy_pct": a, "setting": f"{rep['max_retries']} retries"} for d, a in rep["accuracy_by_difficulty"].items()]
    if base:
        rows += [{"difficulty": d, "accuracy_pct": a, "setting": "no retries"} for d, a in base["accuracy_by_difficulty"].items()]
        st.success(f"Critic retry loop effect: {base['accuracy_pct']}% → {rep['accuracy_pct']}% accuracy")
    fig = px.bar(pd.DataFrame(rows), x="difficulty", y="accuracy_pct", color="setting", barmode="group", title="Accuracy by difficulty")
    st.plotly_chart(style_figure(fig), key="eval_fig")
    st.dataframe(pd.DataFrame(rep["cases"])[["id", "difficulty", "question", "correct", "retries", "latency_s", "reason"]], hide_index=True)


def tab_how() -> None:
    st.markdown("#### How a question becomes an answer")
    st.graphviz_chart(flow_dot())
    cards = [
        ("00 · GUARDRAIL", "Input Guardrail", "Rejects prompt-injection, oversized and off-topic questions before any LLM call.", ["regex", "keywords"]),
        ("01 · SCHEMA", "Schema Agent", "Profiles every table, embeds columns into Qdrant and retrieves relevant columns plus verified past queries.", ["pandas", "Qdrant", "fastembed"]),
        ("02 · PLAN", "Planner Agent", "Turns the question into a short analytical plan. Output is validated by a Pydantic schema.", ["LLM", "Pydantic"]),
        ("03 · CODE", "Code Agent", "Writes DuckDB SQL (or pandas), passes AST / keyword safety checks, then runs it in an isolated subprocess with a timeout.", ["DuckDB", "AST guard", "sandbox"]),
        ("04 · CRITIC", "Critic Agent", "Validates the result, audits it with the LLM and sends specific feedback back to the Code Agent. Approved queries are saved.", ["retry loop", "Qdrant"]),
        ("05 · VIZ", "Viz Agent", "Proposes a chart spec, checks it against real columns and renders interactive Plotly; falls back to rules.", ["Plotly", "heuristics"]),
        ("06 · REPORT", "Report Agent", "Writes an executive summary using only numbers from the verified result table.", ["LLM", "grounded"]),
    ]
    for row in range(0, len(cards), 3):
        for col, c in zip(st.columns(3), cards[row:row + 3]):
            col.markdown(agent_card(*c), unsafe_allow_html=True)
    st.markdown("#### Under the hood")
    st.markdown(
        chips(["LangGraph", "Gemini", "Groq", "Qdrant", "fastembed", "DuckDB", "Pandas", "Plotly", "Pydantic", "FastAPI", "SQLite", "Streamlit", "pytest", "GitHub Actions"], blue=True),
        unsafe_allow_html=True,
    )
    st.markdown(
        "- **Guardrails** at three points: question in, code before execution, result before it is trusted.\n"
        "- **Sandbox**: generated code runs in a child process with no API keys in its environment, a CPU/memory cap and a hard timeout.\n"
        "- **Memory**: Qdrant stores schema vectors and critic-approved queries, so similar questions reuse proven code.\n"
        "- **Observability**: every step records duration, status, attempt and token usage; runs persist to SQLite.\n"
        "- **Evaluation**: a 30-question benchmark scores answers against reference SQL, with and without the retry loop.\n"
        "- **Same engine, two doors**: this UI and the REST/SSE API (`uvicorn app.api:app`) call one pipeline."
    )


last = st.session_state.get("last_run")
t_an, t_flow, t_code, t_rag, t_data, t_obs, t_eval, t_how = st.tabs(
    ["Analysis", "Agent Flow", "Code & Plan", "RAG Context", "Data Explorer", "Observability", "Evaluation", "How it works"]
)
with t_an:
    tab_analysis(last)
with t_flow:
    tab_flow(last)
with t_code:
    tab_code(last)
with t_rag:
    tab_rag(last)
with t_data:
    tab_data()
with t_obs:
    tab_observability()
with t_eval:
    tab_eval()
with t_how:
    tab_how()
