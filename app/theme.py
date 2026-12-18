"""White & Blue theme: CSS, Plotly styling and small HTML helpers."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

WHITE, SURFACE, BORDER, TEXT, MUTED = "#FFFFFF", "#F8FAFC", "#E2E8F0", "#0F172A", "#64748B"
BLUE, BLUE_DARK, BLUE_SOFT = "#2563EB", "#1D4ED8", "#DBEAFE"
BLUE_SEQUENCE = ["#1D4ED8", "#3B82F6", "#93C5FD", "#1E3A8A", "#60A5FA", "#BFDBFE", "#0EA5E9", "#64748B"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; color: {TEXT}; }}
.stApp {{ background: {WHITE}; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2rem; max-width: 1200px; }}
[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
[data-testid="stSidebar"] .stButton > button {{ width: 100%; text-align: left; justify-content: flex-start; }}
h1, h2, h3, h4, h5 {{ color: {TEXT}; letter-spacing: -0.01em; font-weight: 600; }}
.brand {{ display:flex; align-items:center; gap:.6rem; margin-bottom:.4rem; }}
.brand .dot {{ width:34px; height:34px; border-radius:10px; background:linear-gradient(135deg,{BLUE_DARK},{BLUE});
  color:#fff; display:flex; align-items:center; justify-content:center; font-weight:700; }}
.brand .name {{ font-weight:700; font-size:1.05rem; }}
.brand .sub {{ color:{MUTED}; font-size:.78rem; margin-top:-2px; }}
.hero h1 {{ font-size: 2rem; margin-bottom:.1rem; }}
.hero p {{ color:{MUTED}; margin-top:0; }}
.kpi {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:14px; padding:1rem 1.1rem; }}
.kpi .label {{ color:{MUTED}; font-size:.74rem; text-transform:uppercase; letter-spacing:.06em; font-weight:600; }}
.kpi .value {{ color:{BLUE_DARK}; font-size:1.65rem; font-weight:700; line-height:1.25; }}
.kpi .sub {{ color:{MUTED}; font-size:.78rem; }}
.card {{ background:{WHITE}; border:1px solid {BORDER}; border-radius:14px; padding:1.1rem 1.3rem; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
.step {{ display:flex; gap:.8rem; align-items:flex-start; padding:.75rem 1rem; border:1px solid {BORDER};
  border-left:4px solid {BLUE}; border-radius:12px; background:{WHITE}; margin-bottom:.55rem; }}
.step.failed {{ border-left-color:#DC2626; }} .step.retry {{ border-left-color:#F59E0B; }}
.step .idx {{ color:{MUTED}; font-weight:600; min-width:1.6rem; }}
.step .title {{ font-weight:600; }} .step .meta {{ color:{MUTED}; font-size:.78rem; }}
.step .summary {{ color:#334155; font-size:.88rem; margin-top:.15rem; }}
.badge {{ display:inline-block; padding:.12rem .55rem; border-radius:999px; font-size:.7rem; font-weight:600; margin-left:.4rem; }}
.badge.success {{ background:{BLUE_SOFT}; color:{BLUE_DARK}; }}
.badge.retry {{ background:#FEF3C7; color:#B45309; }}
.badge.failed {{ background:#FEE2E2; color:#B91C1C; }}
.badge.skipped {{ background:{BORDER}; color:{MUTED}; }}
.stButton > button {{ border-radius:10px; border:1px solid {BORDER}; background:{WHITE}; color:{TEXT}; font-weight:500; }}
.stButton > button:hover {{ border-color:{BLUE}; color:{BLUE_DARK}; background:{SURFACE}; }}
.stButton > button[kind="primary"] {{ background:{BLUE_DARK}; border-color:{BLUE_DARK}; color:#fff; }}
.stButton > button[kind="primary"]:hover {{ background:{BLUE}; border-color:{BLUE}; color:#fff; }}
.stDownloadButton > button {{ border-radius:10px; border:1px solid {BLUE}; color:{BLUE_DARK}; background:{WHITE}; }}
[data-baseweb="tab-list"] {{ gap:.4rem; border-bottom:1px solid {BORDER}; }}
[data-baseweb="tab"] {{ font-weight:500; }}
[aria-selected="true"][data-baseweb="tab"] {{ color:{BLUE_DARK}; }}
[data-baseweb="tab-highlight"] {{ background-color:{BLUE_DARK}; }}
.stTextArea textarea {{ border-radius:12px; border:1px solid {BORDER}; background:{WHITE}; }}
.stTextArea textarea:focus {{ border-color:{BLUE}; box-shadow:0 0 0 1px {BLUE}; }}
[data-testid="stStatusWidget"], [data-testid="stExpander"] {{ border-radius:12px; }}
.banner {{ background:linear-gradient(120deg,{BLUE_DARK} 0%,{BLUE} 60%,#60A5FA 100%); color:#fff; border-radius:18px;
  padding:1.5rem 1.8rem; margin-bottom:1.1rem; }}
.banner h1 {{ color:#fff; font-size:1.9rem; margin:0 0 .25rem 0; }}
.banner p {{ color:#DBEAFE; margin:0; max-width:46rem; }}
.chip {{ display:inline-block; padding:.2rem .65rem; border-radius:999px; border:1px solid {BORDER}; background:{WHITE};
  color:#334155; font-size:.76rem; font-weight:500; margin:.15rem .25rem .15rem 0; }}
.chip.blue {{ background:{BLUE_SOFT}; color:{BLUE_DARK}; border-color:#BFDBFE; }}
.agent-card {{ background:{WHITE}; border:1px solid {BORDER}; border-radius:14px; padding:1rem 1.1rem; height:100%;
  box-shadow:0 1px 2px rgba(15,23,42,.04); margin-bottom:.8rem; }}
.agent-card .n {{ color:{BLUE}; font-weight:700; font-size:.78rem; letter-spacing:.06em; }}
.agent-card .t {{ font-weight:600; font-size:1.02rem; margin:.1rem 0 .3rem 0; }}
.agent-card .d {{ color:#475569; font-size:.86rem; }}
.pill-row {{ margin:.2rem 0 .6rem 0; }}
.tok {{ color:{MUTED}; font-size:.74rem; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="kpi"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(str(value))}</div><div class="sub">{html.escape(sub)}</div></div>'
    )


def badge(status: str) -> str:
    return f'<span class="badge {html.escape(status)}">{html.escape(status.capitalize())}</span>'


def chips(items: list[str], blue: bool = False) -> str:
    cls = "chip blue" if blue else "chip"
    return "".join(f'<span class="{cls}">{html.escape(i)}</span>' for i in items)


def agent_card(num: str, title: str, desc: str, tech: list[str]) -> str:
    return (
        f'<div class="agent-card"><div class="n">{html.escape(num)}</div><div class="t">{html.escape(title)}</div>'
        f'<div class="d">{html.escape(desc)}</div><div style="margin-top:.5rem">{chips(tech, blue=True)}</div></div>'
    )


def step_card(rec: dict) -> str:
    """HTML for one timeline step."""
    tokens = ""
    if rec.get("llm_calls"):
        tokens = f' · {rec["llm_calls"]} LLM call(s) · {rec.get("tokens_in", 0):,} in / {rec.get("tokens_out", 0):,} out tokens'
    attempt = f" · attempt {rec['attempt']}" if rec["agent"] in ("Code Agent", "Critic Agent") and rec["attempt"] > 1 else ""
    return (
        f'<div class="step {html.escape(rec["status"])}"><div class="idx">{rec["index"]:02d}</div><div>'
        f'<div class="title">{html.escape(rec["agent"])}{badge(rec["status"])}</div>'
        f'<div class="meta">{rec["duration_s"]:.2f}s{attempt}{tokens}</div>'
        f'<div class="summary">{html.escape(rec["summary"])}</div></div></div>'
    )


def style_figure(fig: go.Figure) -> go.Figure:
    """Apply the white & blue look to any Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(family="Inter, Segoe UI, sans-serif", color=TEXT, size=13),
        title=dict(font=dict(size=16, color=TEXT), x=0.01),
        colorway=BLUE_SEQUENCE,
        margin=dict(l=20, r=20, t=60, b=30),
        legend=dict(bgcolor="rgba(255,255,255,0)", borderwidth=0),
        hoverlabel=dict(bgcolor=WHITE, bordercolor=BORDER, font_color=TEXT),
    )
    fig.update_xaxes(gridcolor=BORDER, linecolor=BORDER, zeroline=False)
    fig.update_yaxes(gridcolor=BORDER, linecolor=BORDER, zeroline=False)
    return fig
