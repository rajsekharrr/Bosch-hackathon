"""Shared data loading, styling and analysis helpers for the LogPulse dashboard pages."""

from __future__ import annotations

import html
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from shared.schemas import (
        ADVISOR_REPORT_PATH,
        ANOMALIES_PATH,
        EVALUATION_METRICS_PATH,
        METRICS_PATH,
        PREDICTIONS_PATH,
        RCA_GRAPH_PATH,
        UNIFIED_LOGS_PATH,
    )
except Exception:  # pragma: no cover - keeps the UI alive if shared/ moves
    UNIFIED_LOGS_PATH = "data/processed/unified_logs.csv"
    METRICS_PATH = "data/processed/metrics_5min.csv"
    ANOMALIES_PATH = "data/processed/anomalies.json"
    EVALUATION_METRICS_PATH = "data/processed/evaluation_metrics.json"
    PREDICTIONS_PATH = "data/processed/predictions.json"
    RCA_GRAPH_PATH = "data/processed/rca_graph.json"
    ADVISOR_REPORT_PATH = "data/processed/advisor_report.json"

# Kept local to the UI until the shared-contract owner chooses to formalize it.
PREDICTION_METRICS_PATH = "data/processed/prediction_metrics.json"

try:
    import p4_agents  # type: ignore
except Exception:
    p4_agents = None

# Incident-report palettes: paper page, ink masthead, blue accent, rust highlight.
# Red / amber / green / blue are reserved for status and RCA roles.
THEMES = {
    "Light": {
        "paper": "#F4F2EC", "card": "#FBFAF7", "ink": "#15181C", "text": "#1D2125",
        "line": "#DAD6CC", "line_soft": "#E8E4DB", "muted": "#5F646A", "faint": "#8C9096",
        "accent": "#1F5F8B", "accent2": "#C2410C", "code_bg": "#EAE7DF", "bar": "#CFCBC1",
        "strip0": "#E6E2D8", "strip1": "#EBD6A9", "label_bg": "rgba(244,242,236,0.92)",
        "steps": ["#E5EEE6", "#F3ECDD", "#F3E5DD", "#F1DEDA"], "template": "plotly_white",
        "red": "#B83A2E", "amber": "#C27C0E", "green": "#2E7D4F", "blue": "#2F5F8F", "grey": "#8A8F95",
    },
    "Dark": {
        "paper": "#131518", "card": "#1A1D21", "ink": "#0A0B0D", "text": "#E7E5E0",
        "line": "#2E3238", "line_soft": "#24282D", "muted": "#A5AAB0", "faint": "#787E85",
        "accent": "#6FA8D6", "accent2": "#E8834F", "code_bg": "#23272C", "bar": "#3A3F46",
        "strip0": "#24282D", "strip1": "#5A4A2A", "label_bg": "rgba(19,21,24,0.9)",
        "steps": ["#1E2A22", "#2C2718", "#2E221B", "#33201E"], "template": "plotly_dark",
        "red": "#E0594C", "amber": "#E0A23A", "green": "#4FB07A", "blue": "#6A9BD1", "grey": "#8A8F95",
    },
}
C: Dict[str, Any] = dict(THEMES["Light"])
RISK_COLOR: Dict[str, str] = {}
ROLE_COLOR: Dict[str, str] = {}
ROLE_LABEL = {"root_cause": "Root cause", "propagator": "Propagator", "victim": "Victim", "service": "Service"}


def apply_theme(mode: str) -> None:
    """Swap the palette in place so every page reads the active theme through ``C``."""
    C.clear()
    C.update(THEMES.get(mode, THEMES["Light"]))
    RISK_COLOR.update({"LOW": C["green"], "MEDIUM": C["amber"], "HIGH": C["red"], "CRITICAL": C["red"]})
    ROLE_COLOR.update({"root_cause": C["red"], "propagator": C["amber"], "victim": C["blue"], "service": C["grey"]})


apply_theme("Light")
DATASETS = {"OpenStack": "openstack", "BGL": "bgl"}
SOURCES = [
    ("metrics", METRICS_PATH),
    ("logs", UNIFIED_LOGS_PATH),
    ("anomalies", ANOMALIES_PATH),
    ("eval", EVALUATION_METRICS_PATH),
    ("predictions", PREDICTIONS_PATH),
    ("prediction backtest", PREDICTION_METRICS_PATH),
    ("rca graph", RCA_GRAPH_PATH),
    ("advisor", ADVISOR_REPORT_PATH),
]


def available_datasets() -> Dict[str, str]:
    ds = dict(DATASETS)
    if st.session_state.get("custom_pipeline"):
        ds["Custom Upload"] = "custom_upload"
    return ds


def run_custom_upload_pipeline(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """Parse an uploaded .log/.csv file and run P1 -> P2 -> P3 -> P4 in memory."""
    from p1_data.ingest import process_uploaded_log
    from p2_anomaly.detector import detect_anomalies_from_frames
    from p2_anomaly.predictor import predict_failure_from_metrics
    from p3_graph.correlator import build_rca_graph_from_df

    ds_key = "custom_upload"
    logs_df, metrics_df = process_uploaded_log(file_bytes, filename, dataset_name=ds_key)
    anoms, eval_metrics = detect_anomalies_from_frames(metrics_df, logs_df)
    preds = predict_failure_from_metrics(metrics_df)
    rca_all = build_rca_graph_from_df(logs_df)

    logs_prep = logs_df.copy()
    if not logs_prep.empty:
        logs_prep["raw_message"] = logs_prep["raw_message"].fillna("").astype(str)
        logs_prep["ts"] = pd.to_datetime(logs_prep["timestamp"], errors="coerce", format="mixed")
        logs_prep["bucket"] = logs_prep["ts"].dt.floor("5min")
        logs_prep["_search"] = (
            logs_prep["service"].astype(str) + " " + logs_prep["level"].astype(str) + " " + logs_prep["raw_message"]
        ).str.lower()
    else:
        logs_prep["ts"] = pd.Series(dtype="datetime64[ns]")
        logs_prep["bucket"] = pd.Series(dtype="datetime64[ns]")
        logs_prep["_search"] = pd.Series(dtype=str)

    metrics_prep = metrics_df.copy()
    if not metrics_prep.empty:
        metrics_prep["time_bucket"] = pd.to_datetime(metrics_prep["time_bucket"])

    pred = preds.get(ds_key)
    rca = rca_all.get(ds_key) or {"nodes": [], "edges": [], "root_cause_services": [], "timeline_events": []}
    report = None
    if p4_agents is not None and hasattr(p4_agents, "register_custom_dataset"):
        try:
            p4_agents.register_custom_dataset(
                ds_key,
                logs_df=logs_df,
                metrics_df=metrics_df,
                anomalies=anoms,
                prediction=pred,
                rca=rca,
                display=f"Custom Upload ({filename})",
            )
            report = p4_agents.run_incident_pipeline(ds_key, save=False)
        except Exception:
            report = None

    bundle = {
        "filename": filename,
        "dataset": ds_key,
        "logs": logs_prep,
        "metrics": metrics_prep,
        "anomalies": anoms,
        "eval_metrics": eval_metrics,
        "predictions": preds,
        "rca": rca_all,
        "advisor": {ds_key: report} if report else {},
    }
    st.session_state["custom_pipeline"] = bundle
    return bundle


def sample_incident_log_bytes() -> bytes:
    """Generate a realistic multi-service sample log with normal bursts + an error cascade."""
    from datetime import datetime, timedelta

    lines: List[str] = []
    t0 = datetime(2026, 12, 7, 10, 0, 0)
    for bucket_idx in range(16):
        bt = t0 + timedelta(minutes=bucket_idx * 5)
        vol = 35 if bucket_idx in (4, 5) else 12  # buckets 4-5: normal high-volume traffic surge
        for j in range(vol):
            ts = (bt + timedelta(seconds=j * 6)).strftime("%Y-%m-%d %H:%M:%S.000")
            if bucket_idx >= 11:
                if j < 5:
                    lines.append(f"{ts} ERROR auth.gateway: Token validation timeout connecting to db.primary (pool exhausted)")
                elif j < 8:
                    lines.append(f"{ts} FATAL order.api: Upstream auth.gateway 503 failure; circuit breaker tripped")
                else:
                    lines.append(f"{ts} INFO worker.queue: Retrying failed order batch #{bucket_idx}_{j}")
            else:
                lines.append(f"{ts} INFO api.ingress: GET /healthz status=200 latency_ms=14")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(ROOT, path)


def agents_ready() -> bool:
    return p4_agents is not None and hasattr(p4_agents, "ask_logs")


def pipeline_ready() -> bool:
    return p4_agents is not None and hasattr(p4_agents, "run_incident_pipeline")


def css() -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');

html, body, .stApp, .stMarkdown, button, input, textarea, [data-baseweb] {{
    font-family: 'IBM Plex Sans', system-ui, sans-serif; font-feature-settings: "tnum" 1;
}}
.stApp {{ background: {C['paper']}; color: {C['text']}; }}
header[data-testid="stHeader"] {{ background: transparent; pointer-events: none; }}
header[data-testid="stHeader"] * {{ pointer-events: auto; }}
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] {{ display: none !important; }}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] button {{
    background: {C['accent2']} !important; color: #FFFFFF !important; border-radius: 6px !important;
    box-shadow: 0 2px 6px rgba(0,0,0,0.22);
}}
section[data-testid="stSidebar"] {{ background: {C['card']}; border-right: 1px solid {C['line']}; min-width: 290px; }}
.block-container {{ padding-top: 2.6rem !important; padding-bottom: 2rem; max-width: 1240px; }}
.stMarkdown p, .stMarkdown li {{ font-size: 14px; line-height: 1.6; color: {C['text']}; }}
.stMarkdown code {{ font-family:'IBM Plex Mono', monospace; font-size:12.5px; color:{C['accent']}; background:{C['code_bg']}; border-radius:3px; padding:1px 4px; }}
[data-testid="stWidgetLabel"] p {{ font-size: 12px !important; color: {C['muted']} !important; font-weight: 500 !important; }}

/* Masthead: ink band holding brand, page links and dataset switch (sidebar-safe width) */
[data-testid="stMain"], .stMain {{ overflow-x: hidden; }}
.st-key-mast {{
    background: {C['ink']}; width: 100% !important; max-width: 100% !important;
    padding: 16px 24px 0 !important; margin: 0 !important; border-radius: 6px;
    border-bottom: 3px solid {C['accent2']}; box-sizing: border-box;
}}
.st-key-mast [data-testid="stPageLink"] a {{ white-space: nowrap; }}
.st-key-mast .stButton > button p {{ white-space: nowrap; }}
.st-key-mast [data-testid="stWidgetLabel"] {{ display: none; }}
.st-key-mast .brand {{ font-family:'Source Serif 4', Georgia, serif; font-size: 22px; font-weight: 600; color: #F4F2EC; letter-spacing:-0.01em; }}
.st-key-mast .brand span {{ font-family:'IBM Plex Sans', sans-serif; font-size: 12.5px; font-weight: 400; color: #9AA0A6; margin-left: 10px; letter-spacing: 0; }}
.st-key-mast [data-testid="stPageLink"] a {{ padding: 8px 0 12px; border-radius: 0; background: transparent !important; border-bottom: 2px solid transparent; }}
.st-key-mast [data-testid="stPageLink"] a span, .st-key-mast [data-testid="stPageLink"] a p {{ color: #B9BEC4 !important; font-size: 13.5px; font-weight: 500; }}
.st-key-mast [data-testid="stPageLink"] a:hover span, .st-key-mast [data-testid="stPageLink"] a:hover p {{ color: #FFFFFF !important; }}
.st-key-mast button[aria-checked] {{ background: transparent !important; color: #AEB4BA !important; border-color: #3A3F46 !important; }}
.st-key-mast button[aria-checked] p {{ font-size: 13px; }}
.st-key-mast button[aria-checked="true"] {{ background: #F4F2EC !important; color: #15181C !important; border-color: #F4F2EC !important; }}
.st-key-mast button[aria-checked="true"] p {{ color: #15181C !important; font-weight: 600; }}
.st-key-mast .stButton button {{ background: {C['accent2']} !important; color: #FFFFFF !important; border: 1px solid {C['accent2']} !important; }}
.st-key-mast .stButton button p {{ color: #FFFFFF !important; font-weight: 600; }}
.st-key-mast .stButton button:hover {{ filter: brightness(1.08); }}
[data-testid="stPageLink"] a p {{ font-weight: 600; }}

/* Page head */
.pg-head {{ display:grid; grid-template-columns: 64px 1fr; gap: 0 18px; margin: 34px 0 6px; }}
.pg-num {{ font-family:'IBM Plex Mono', monospace; font-size: 13px; font-weight:500; color: {C['accent2']}; padding-top: 12px; border-top: 3px solid {C['accent2']}; }}
.pg-title {{ border-top: 1px solid {C['line']}; padding-top: 6px; }}
.pg-title h1 {{ font-family:'Source Serif 4', Georgia, serif; font-size: 38px; font-weight: 600; line-height:1.15; margin:0; padding:0; color:{C['text']}; letter-spacing:-0.015em; }}
.pg-lede {{ font-size: 16px; line-height: 1.6; color: {C['muted']}; margin-top: 10px; max-width: 760px; }}
.pg-lede b {{ color: {C['text']}; font-weight: 600; }}

.h2 {{ font-family:'Source Serif 4', Georgia, serif; font-size: 21px; font-weight: 600; color:{C['text']}; margin: 36px 0 4px; }}
.h2::before {{ content:''; display:inline-block; width:14px; height:3px; background:{C['accent']}; vertical-align: 6px; margin-right: 10px; }}
.h2-sub {{ font-size: 13px; color:{C['faint']}; margin: 0 0 12px; }}
.note {{ font-size: 12.5px; color:{C['faint']}; margin: 4px 0 12px; }}
.note b {{ color:{C['amber']}; font-weight:600; }}
.muted {{ font-size: 13px; color:{C['muted']}; }}
.dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:7px; vertical-align:1px; }}

/* Facts column: stacked figures with hairlines */
.facts {{ border-top: 1px solid {C['line']}; }}
.fact {{ padding: 12px 0; border-bottom: 1px solid {C['line_soft']}; display:flex; justify-content:space-between; align-items:baseline; gap:12px; }}
.fact .l {{ font-size: 13px; color:{C['muted']}; }}
.fact .v {{ font-size: 22px; font-weight: 500; color:{C['text']}; text-align:right; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.fact .v.mono {{ font-family:'IBM Plex Mono', monospace; font-size: 15px; }}
.fig {{ font-size: 56px; font-weight: 500; line-height: 1; color:{C['text']}; letter-spacing:-0.02em; }}
.fig-l {{ font-size: 13px; color:{C['muted']}; margin-top: 6px; }}

/* Lists */
.rows {{ border-top: 1px solid {C['line']}; }}
.row {{ display:flex; align-items:center; gap:10px; padding: 9px 0; border-bottom: 1px solid {C['line_soft']}; font-size: 13px; }}
.row .n {{ font-family:'IBM Plex Mono', monospace; font-size: 12.5px; color:{C['text']}; flex:1; min-width:0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.row .m {{ color:{C['muted']}; white-space:nowrap; }}
.row .k {{ color:{C['faint']}; min-width: 76px; text-align:right; white-space:nowrap; }}
.next {{ display:grid; grid-template-columns: 34px 1fr; gap: 0 10px; padding: 12px 0; border-bottom:1px solid {C['line_soft']}; }}
.next .i {{ font-family:'IBM Plex Mono', monospace; color:{C['faint']}; font-size: 13px; padding-top: 2px; }}
.next .t {{ font-weight: 600; font-size: 14.5px; color:{C['text']}; }}
.next .d {{ font-size: 13px; color:{C['muted']}; margin-top: 2px; }}
.log {{ font-family:'IBM Plex Mono', monospace; font-size:12px; color:{C['text']}; background:{C['card']};
    border-left: 2px solid var(--lc, {C['red']}); padding:6px 10px; margin:6px 0; white-space:pre-wrap; word-break:break-word; }}
.quote {{ font-family:'Source Serif 4', Georgia, serif; font-size: 26px; line-height: 1.4; color:{C['text']}; border-left: 3px solid {C['accent']}; padding: 4px 0 4px 22px; max-width: 920px; }}
.why {{ font-size: 15px; line-height: 1.75; color:{C['text']}; max-width: 860px; }}
.act {{ display:grid; grid-template-columns: 54px 1fr 170px; gap: 0 18px; padding: 18px 0; border-bottom: 1px solid {C['line_soft']}; align-items:start; }}
.act .i {{ font-family:'Source Serif 4', Georgia, serif; font-size: 30px; color:{C['faint']}; line-height:1; }}
.act .t {{ font-size: 15px; line-height:1.55; color:{C['text']}; }}
.act .p {{ font-size: 12px; font-weight:600; letter-spacing:.04em; margin-bottom: 4px; }}
.act .c {{ font-size: 12.5px; color:{C['muted']}; }}
.bar {{ height: 4px; background:{C['line_soft']}; margin: 6px 0 8px; }}
.bar i {{ display:block; height:100%; background:{C['accent']}; }}

/* Widgets */
.stButton > button {{ border-radius: 3px; border: 1px solid {C['line']}; background: {C['card']}; color: {C['text']}; font-weight: 500; font-size: 13px; box-shadow:none; }}
.stButton > button:hover {{ border-color: {C['accent']}; color: {C['accent']}; }}
div[data-testid="stExpander"] details {{ border: none; border-bottom: 1px solid {C['line']}; border-radius: 0; background: transparent; }}
div[data-testid="stExpander"] summary {{ padding-left: 0; }}
div[data-testid="stChatMessage"] {{ background: transparent; padding: 12px 0; border-bottom: 1px solid {C['line_soft']}; border-radius: 0; }}

.foot {{ display:flex; justify-content:space-between; gap:16px; flex-wrap:wrap; margin-top:56px; padding-top:12px; border-top:1px solid {C['line']}; font-size:12px; color:{C['faint']}; }}
.foot .ok {{ color:{C['green']}; }}
.foot .fb {{ color:{C['amber']}; }}
@media (max-width: 760px) {{
    .pg-head {{ grid-template-columns: 1fr; }}
    .pg-num {{ border-top: none; padding-top: 0; }}
    .pg-title h1 {{ font-size: 30px; }}
    .act {{ grid-template-columns: 40px 1fr; }}
    .act > div:last-child {{ grid-column: 2; margin-top: 8px; }}
}}
</style>
"""


# ---------------------------------------------------------------------------
# Data loading (cache keyed on file mtime so a refresh picks up new merges)
# ---------------------------------------------------------------------------
def _mtime(path: str) -> float:
    p = _abs(path)
    return os.path.getmtime(p) if os.path.exists(p) else -1.0


@st.cache_data(show_spinner=False)
def load_json(path: str, _mtime_key: float) -> Optional[Any]:
    p = _abs(path)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def load_metrics(_mtime_key: float) -> pd.DataFrame:
    p = _abs(METRICS_PATH)
    if not os.path.exists(p):
        return pd.DataFrame(columns=["dataset", "time_bucket", "total_logs", "error_count", "error_rate"])
    df = pd.read_csv(p)
    df["time_bucket"] = pd.to_datetime(df["time_bucket"])
    return df.sort_values(["dataset", "time_bucket"]).reset_index(drop=True)


@st.cache_data(show_spinner="Loading unified logs…")
def load_logs(_mtime_key: float) -> pd.DataFrame:
    p = _abs(UNIFIED_LOGS_PATH)
    if not os.path.exists(p):
        return pd.DataFrame(columns=["log_id", "dataset", "timestamp", "service", "level", "is_error", "label", "raw_message"])
    df = pd.read_csv(p, dtype={"raw_message": str})
    df["raw_message"] = df["raw_message"].fillna("")
    df["ts"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
    df["bucket"] = df["ts"].dt.floor("5min")
    df["_search"] = (df["service"].astype(str) + " " + df["level"].astype(str) + " " + df["raw_message"]).str.lower()
    return df


def load_all() -> Dict[str, Any]:
    return {
        "metrics": load_metrics(_mtime(METRICS_PATH)),
        "logs": load_logs(_mtime(UNIFIED_LOGS_PATH)),
        "anomalies": load_json(ANOMALIES_PATH, _mtime(ANOMALIES_PATH)),
        "eval_metrics": load_json(EVALUATION_METRICS_PATH, _mtime(EVALUATION_METRICS_PATH)),
        "predictions": load_json(PREDICTIONS_PATH, _mtime(PREDICTIONS_PATH)),
        "prediction_metrics": load_json(PREDICTION_METRICS_PATH, _mtime(PREDICTION_METRICS_PATH)),
        "rca": load_json(RCA_GRAPH_PATH, _mtime(RCA_GRAPH_PATH)),
        "advisor": load_json(ADVISOR_REPORT_PATH, _mtime(ADVISOR_REPORT_PATH)),
    }


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def esc(value: Any) -> str:
    return html.escape(str(value))


def severity_band(score: float) -> Tuple[str, str]:
    if score >= 80:
        return "Critical", C["red"]
    if score >= 60:
        return "High", C["red"]
    if score >= 40:
        return "Medium", C["amber"]
    return "Low", C["grey"]


def dot(color: str) -> str:
    return f'<span class="dot" style="background:{color}"></span>'


def page_head(num: str, title: str, lede: str) -> None:
    st.markdown(
        f'<div class="pg-head"><div class="pg-num">{esc(num)}</div>'
        f'<div class="pg-title"><h1>{esc(title)}</h1><div class="pg-lede">{lede}</div></div></div>',
        unsafe_allow_html=True,
    )


def h2(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="h2">{esc(title)}</div>' + (f'<div class="h2-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def fallback_note(file: str, what: str) -> None:
    note(f"<b>Fallback</b> · {esc(file)} is not merged yet, so {what}")


def facts(items: List[Tuple[str, str, bool]]) -> None:
    """Stacked label/value rows. Each item is (label, value, monospace)."""
    st.markdown(
        '<div class="facts">'
        + "".join(f'<div class="fact"><span class="l">{esc(l)}</span>'
                  f'<span class="v{" mono" if mono else ""}" title="{esc(v)}">{esc(v)}</span></div>' for l, v, mono in items)
        + "</div>",
        unsafe_allow_html=True,
    )


def base_layout(fig: go.Figure, height: int = 360, **kw: Any) -> go.Figure:
    layout: Dict[str, Any] = dict(
        template=C["template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=C["muted"], size=12),
        margin=dict(l=4, r=4, t=28, b=4),
        height=height,
        hoverlabel=dict(bgcolor=C["card"], bordercolor=C["line"], font=dict(family="IBM Plex Sans", size=12, color=C["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=C["muted"], size=12)),
    )
    layout.update(kw)
    fig.update_layout(**layout)
    return fig


def incident_strip(metrics: pd.DataFrame, anomalies: List[Dict[str, Any]], height: int = 92) -> go.Figure:
    """One band per 5-minute window, shaded by error rate, with anomaly ticks above it."""
    mb = metrics.copy()
    mb["xl"] = mb["time_bucket"].dt.strftime("%d %b %H:%M")
    rate = mb["error_rate"].to_numpy() * 100
    zmax = max(float(rate.max()), 0.01)
    fig = go.Figure(go.Heatmap(
        x=mb["xl"], y=[""], z=[rate], zmin=0, zmax=zmax, showscale=False, xgap=1,
        colorscale=[[0, C["strip0"]], [0.0001, C["strip1"]], [0.35, C["amber"]], [1, C["red"]]],
        customdata=[np.stack([mb["time_bucket"].dt.strftime("%Y-%m-%d %H:%M"), mb["error_count"], mb["total_logs"]], axis=-1)],
        hovertemplate="<b>%{customdata[0]}</b><br>error rate %{z:.2f}%<br>%{customdata[1]} errors / %{customdata[2]} logs<extra></extra>",
    ))
    an = [a for a in anomalies if pd.to_datetime(a["time_bucket"]) in set(mb["time_bucket"])]
    if an:
        xs = [pd.to_datetime(a["time_bucket"]).strftime("%d %b %H:%M") for a in an]
        fig.add_trace(go.Scatter(
            x=xs, y=[0.78] * len(xs), yaxis="y2", mode="markers", showlegend=False,
            marker=dict(symbol="triangle-down", size=10, color=C["red"]),
            customdata=[[a["severity_score"], ", ".join(a.get("affected_services") or []) or "—"] for a in an],
            hovertemplate="<b>Anomaly</b> %{x}<br>severity %{customdata[0]:.1f}<br>%{customdata[1]}<extra></extra>",
        ))
    base_layout(
        fig, height=height, margin=dict(l=0, r=0, t=14, b=0),
        xaxis=dict(type="category", showgrid=False, tickfont=dict(size=11), ticks="",
                   tickvals=list(mb["xl"].iloc[::max(1, len(mb) // 6)])),
        yaxis=dict(showticklabels=False, domain=[0, 0.62]),
        yaxis2=dict(range=[0, 1], domain=[0.66, 1], visible=False),
    )
    return fig


# ---------------------------------------------------------------------------
# Per-dataset context shared by every page
# ---------------------------------------------------------------------------
def context(ds_label: str) -> Dict[str, Any]:
    ds_map = available_datasets()
    if ds_label not in ds_map:
        ds_label = "OpenStack"
    ds = ds_map[ds_label]
    if ds == "custom_upload" and st.session_state.get("custom_pipeline"):
        custom = st.session_state["custom_pipeline"]
        data = {
            "metrics": custom["metrics"],
            "logs": custom["logs"],
            "anomalies": custom["anomalies"],
            "eval_metrics": custom["eval_metrics"],
            "predictions": custom["predictions"],
            "prediction_metrics": {},
            "rca": custom["rca"],
            "advisor": custom["advisor"],
        }
    else:
        data = load_all()
    metrics = data["metrics"][data["metrics"]["dataset"] == ds].copy()
    logs = data["logs"][data["logs"]["dataset"] == ds]
    anoms_raw, anoms_live = dataset_anomalies(data, ds)
    anoms_all = [a for a in anoms_raw if str(a.get("status", "Confirmed Anomaly")) != "Normal Traffic Spike (Suppressed)"]
    anoms_suppressed = [a for a in anoms_raw if str(a.get("status", "")) == "Normal Traffic Spike (Suppressed)"]
    eval_all = data.get("eval_metrics") if isinstance(data.get("eval_metrics"), dict) else {}
    eval_ds = eval_all.get(ds) or {}
    rca, rca_live = dataset_rca(data, ds, logs)
    pred = (data["predictions"] or {}).get(ds) if isinstance(data["predictions"], dict) else None
    prediction_eval_all = data.get("prediction_metrics") if isinstance(data.get("prediction_metrics"), dict) else {}
    prediction_eval = prediction_eval_all.get(ds) or {}
    risk = (pred or {}).get("risk_level", "UNKNOWN")

    roots = rca.get("root_cause_services") or []
    if roots:
        at_risk = roots[0]
    elif anoms_all and anoms_all[0]["affected_services"]:
        at_risk = pd.Series([s for a in anoms_all for s in a["affected_services"]]).mode()[0]
    else:
        at_risk = "—"

    g = nx.DiGraph()
    for n in rca.get("nodes", []):
        g.add_node(n["id"])
    for e in rca.get("edges", []):
        g.add_edge(e["source"], e["target"])

    total_logs = int(metrics["total_logs"].sum()) if not metrics.empty else len(logs)
    total_err = int(metrics["error_count"].sum()) if not metrics.empty else int(logs["is_error"].sum())
    return {
        "data": data, "ds": ds, "ds_label": ds_label, "metrics": metrics, "logs": logs,
        "anoms_all": anoms_all, "anoms_suppressed": anoms_suppressed, "anoms_raw": anoms_raw,
        "anoms_live": anoms_live, "eval_ds": eval_ds, "eval_all": eval_all,
        "rca": rca, "rca_live": rca_live, "graph": g,
        "prediction_eval": prediction_eval,
        "pred": pred, "risk": risk, "risk_c": RISK_COLOR.get(risk, C["grey"]), "at_risk": at_risk,
        "total_logs": total_logs, "total_err": total_err,
        "err_rate": (total_err / total_logs * 100) if total_logs else 0.0,
        "peak_rate": float(metrics["error_rate"].max() * 100) if not metrics.empty else 0.0,
        "span": (f"{metrics['time_bucket'].min():%d %b %Y %H:%M} – {metrics['time_bucket'].max():%d %b %Y %H:%M}"
                 if not metrics.empty else ""),
    }


def min_severity() -> int:
    return int(st.session_state.get("min_sev", 0))


def dataset_anomalies(data: Dict[str, Any], ds: str) -> Tuple[List[Dict[str, Any]], bool]:
    """Return anomaly records for ``ds`` and whether they came from anomalies.json."""
    raw = data["anomalies"]
    if isinstance(raw, list):
        return [a for a in raw if str(a.get("dataset", "")).lower() == ds], True
    # Fallback: rolling z-score on metrics_5min.csv error_rate.
    m = data["metrics"]
    m = m[m["dataset"] == ds].copy()
    if m.empty:
        return [], False
    base = m["error_rate"].shift(1).rolling(10, min_periods=3)
    z = (m["error_rate"] - base.mean()) / base.std().replace(0, np.nan)
    m["z"] = z.fillna(0)
    out = []
    for i, r in m[(m["z"] >= 3) & (m["error_count"] > 0)].iterrows():
        out.append(
            {
                "anomaly_id": f"fallback_{ds}_{i}",
                "dataset": ds,
                "time_bucket": r["time_bucket"].strftime("%Y-%m-%d %H:%M:%S"),
                "severity_score": float(min(100.0, 40 + r["z"] * 5)),
                "affected_services": [],
                "reason": f"Error rate {r['error_rate']:.2%} with rolling z-score {r['z']:.1f} (metrics fallback).",
                "evidence_logs": [],
            }
        )
    return out, False


def dataset_rca(data: Dict[str, Any], ds: str, logs: pd.DataFrame) -> Tuple[Dict[str, Any], bool]:
    raw = data["rca"]
    if isinstance(raw, dict) and isinstance(raw.get(ds), dict):
        return raw[ds], True
    # Fallback: per-service error counts from unified logs, earliest failing service as suspect.
    errs = logs[logs["is_error"] == 1]
    if errs.empty:
        return {"nodes": [], "edges": [], "root_cause_services": [], "timeline_events": []}, False
    agg = errs.groupby("service").agg(error_count=("log_id", "count"), first=("ts", "min")).sort_values("first")
    root = agg.index[0]
    mx = agg["error_count"].max()
    nodes = [
        {
            "id": s,
            "label": s,
            "error_count": int(r["error_count"]),
            "severity": round(float(r["error_count"] / mx), 4),
            "role": "root_cause" if s == root else "victim",
            "is_root_cause": s == root,
            "first_error_time": str(r["first"]),
        }
        for s, r in agg.iterrows()
    ]
    events = [
        {"timestamp": str(r["ts"]), "service": r["service"], "event": r["raw_message"], "severity": r["level"]}
        for _, r in errs.sort_values("ts").groupby("service").head(3).iterrows()
    ]
    return {"nodes": nodes, "edges": [], "root_cause_services": [root], "timeline_events": events}, False


def node_role(node: Dict[str, Any], g: nx.DiGraph) -> str:
    role = node.get("role")
    if role in ROLE_COLOR:
        return role
    if node.get("is_root_cause"):
        return "root_cause"
    nid = node.get("id")
    if nid in g and g.out_degree(nid) > 0:
        return "propagator"
    if nid in g and g.in_degree(nid) > 0:
        return "victim"
    return "victim" if node.get("error_count", 0) else "service"


def heuristic_advisor(ds_label: str, pred: Optional[Dict[str, Any]], rca: Dict[str, Any],
                      anomalies: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Rule-based stand-in for p4_agents until advisor_report.json is merged."""
    roots = rca.get("root_cause_services") or []
    root = roots[0] if roots else (anomalies[0]["affected_services"][0] if anomalies and anomalies[0]["affected_services"] else "unknown")
    nodes = {n["id"]: n for n in rca.get("nodes", [])}
    props = [n["id"] for n in rca.get("nodes", []) if n.get("role") == "propagator"]
    victims = [n["id"] for n in rca.get("nodes", []) if n.get("role") == "victim"]
    prob = float(pred.get("failure_probability", 0.0)) if pred else 0.0
    risk = pred.get("risk_level", "UNKNOWN") if pred else "UNKNOWN"
    top = max(anomalies, key=lambda a: a["severity_score"]) if anomalies else None
    first_evt = next((e for e in rca.get("timeline_events", []) if e.get("service") == root), None)

    why = [f"<b>{esc(root)}</b> is the earliest failing service"]
    if root in nodes and nodes[root].get("first_error_time"):
        why[-1] += f" (first error at {esc(str(nodes[root]['first_error_time'])[:19])})"
    why[-1] += f" and carries {nodes.get(root, {}).get('error_count', 'most')} error events."
    if props:
        why.append(f"Its failures fan out through {len(props)} propagator service(s): {esc(', '.join(props[:4]))}.")
    if victims:
        why.append(f"Downstream victims showing secondary errors: {esc(', '.join(victims[:4]))}.")
    if top:
        why.append(f"The sharpest anomaly window ({esc(top['time_bucket'])}) scored {top['severity_score']:.1f}/100. {esc(top['reason'])}")
    if pred and pred.get("drivers"):
        why.append(f"Forecast: {esc(pred['drivers'][0])}")

    snippet = (first_evt or {}).get("event") or (top["evidence_logs"][0] if top and top["evidence_logs"] else "")
    conf = round(min(0.95, 0.55 + prob * 0.4 + (0.1 if rca.get("edges") else 0)), 2)
    actions = [
        {
            "action": f"Isolate and inspect {root}: start from its first failing event"
            + (f" — “{snippet[:110]}”" if snippet else "."),
            "confidence": conf,
            "expected_recovery": "15–30 min",
            "priority": "P1",
        }
    ]
    if props:
        actions.append(
            {
                "action": f"Rate-limit or drain traffic through {', '.join(props[:3])} to stop failure propagation while {root} is remediated.",
                "confidence": round(conf - 0.08, 2),
                "expected_recovery": "5–10 min",
                "priority": "P1",
            }
        )
    if victims:
        actions.append(
            {
                "action": f"Verify {', '.join(victims[:3])} recover once the root cause is fixed; restart only if errors persist for 2+ windows.",
                "confidence": round(conf - 0.15, 2),
                "expected_recovery": "10–20 min",
                "priority": "P2",
            }
        )
    actions.append(
        {
            "action": f"Add an early-warning alert on 5-min error_rate z-score ≥ 3 for {ds_label} so on-call is paged at the first surge, not after the outage.",
            "confidence": 0.7,
            "expected_recovery": "Preventive",
            "priority": "P3",
        }
    )
    summary = f"{ds_label} is at {risk} risk ({prob * 100:.1f}% failure probability) with {len(anomalies)} anomaly window(s); suspected root cause {root}."
    return {"summary": summary, "why_happening": " ".join(why), "recommended_actions": actions, "confidence": conf}


def _as_fraction(value: Any) -> float:
    """P4 actions score confidence 0-100; the report total and the UI fallback use 0-1."""
    number = float(value or 0.0)
    return number / 100 if number > 1 else number


def normalize_actions(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for i, a in enumerate(report.get("recommended_actions") or []):
        if isinstance(a, dict):
            out.append(
                {
                    "action": a.get("action") or a.get("title") or a.get("description") or str(a),
                    "confidence": _as_fraction(a.get("confidence", report.get("confidence", 0.0))),
                    "expected_recovery": a.get("expected_recovery") or a.get("eta") or "—",
                    "priority": a.get("priority") or f"P{min(i + 1, 3)}",
                }
            )
        else:
            out.append(
                {
                    "action": str(a),
                    "confidence": float(report.get("confidence", 0.0) or 0.0),
                    "expected_recovery": "—",
                    "priority": f"P{min(i + 1, 3)}",
                }
            )
    return out


# ---------------------------------------------------------------------------
# Natural-language Q&A fallback
# ---------------------------------------------------------------------------
STOPWORDS = set(
    "a an the is are was were be been of to in on for with and or what whats what's which who why how when where "
    "my your our their this that these those it its me show tell give find any all there do does did can could "
    "logs log much many time until service services please about from at by".split()
)


def fallback_answer(question: str, ds: str, ds_label: str, data: Dict[str, Any], logs: pd.DataFrame,
                    anomalies: List[Dict[str, Any]], rca: Dict[str, Any]) -> Tuple[str, Optional[pd.DataFrame]]:
    q = question.lower().strip()
    pred = (data["predictions"] or {}).get(ds)

    if "root cause" in q or "root-cause" in q or "culprit" in q:
        roots = rca.get("root_cause_services") or []
        if not roots:
            return f"I couldn't identify a root cause for **{ds_label}** — no error events were found.", None
        nodes = {n["id"]: n for n in rca.get("nodes", [])}
        r = roots[0]
        n = nodes.get(r, {})
        lines = [f"**{r}** is the most likely root cause in {ds_label}."]
        if n.get("first_error_time"):
            lines.append(f"- It failed first, at `{str(n['first_error_time'])[:23]}`.")
        if n.get("error_count") is not None:
            lines.append(f"- It produced **{n['error_count']:,}** error events.")
        outs = sorted((e for e in rca.get("edges", []) if e.get("source") == r), key=lambda e: -float(e.get("weight", 0)))
        if outs:
            lines.append("- Propagates to: " + ", ".join(f"`{e['target']}` (~{e.get('avg_lag_sec', 0):.0f}s lag)" for e in outs[:4]))
        svc_logs = logs[logs["service"] == r]
        flagged = svc_logs[(svc_logs["is_error"] == 1) | (svc_logs["label"] == 1)]
        ev = (flagged if not flagged.empty else svc_logs).sort_values("ts").head(8)
        return "\n".join(lines), ev[["timestamp", "service", "level", "raw_message"]] if not ev.empty else None

    if any(k in q for k in ("time until", "time to failure", "ttf", "how long", "when will", "fail")):
        if not pred:
            return "predictions.json isn't merged yet, so I can't forecast time-to-failure.", None
        ttf = pred.get("time_to_failure_minutes")
        head = (
            f"**~{ttf:.0f} minutes** until projected failure." if ttf is not None
            else "**No failure is currently projected** — the error trajectory isn't climbing toward critical thresholds."
        )
        body = [
            head,
            f"- Risk level: **{pred.get('risk_level')}** · failure probability **{pred.get('failure_probability', 0) * 100:.1f}%**",
            f"- Trend slope: `{pred.get('trend_slope')}` per 5-min bucket",
        ]
        body += [f"- {d}" for d in pred.get("drivers", [])]
        return "\n".join(body), None

    if "what's with" in q or "whats with" in q or "summary" in q or "overview" in q or "status" in q or "health" in q:
        m = data["metrics"]
        m = m[m["dataset"] == ds]
        total = int(m["total_logs"].sum()) if not m.empty else len(logs)
        errors = int(m["error_count"].sum()) if not m.empty else int(logs["is_error"].sum())
        top = logs[logs["is_error"] == 1]["service"].value_counts().head(3)
        lines = [
            f"Here's the state of **{ds_label}** logs:",
            f"- **{total:,}** logs across **{len(m)}** five-minute windows, **{errors:,}** errors ({(errors / total * 100) if total else 0:.2f}%).",
            f"- **{len(anomalies)}** anomaly window(s) detected"
            + (f"; worst at `{max(anomalies, key=lambda a: a['severity_score'])['time_bucket']}` "
               f"(severity {max(a['severity_score'] for a in anomalies):.1f})." if anomalies else "."),
        ]
        if not top.empty:
            lines.append("- Noisiest error sources: " + ", ".join(f"`{s}` ({c:,})" for s, c in top.items()))
        if rca.get("root_cause_services"):
            lines.append(f"- Suspected root cause: **{rca['root_cause_services'][0]}**")
        if pred:
            lines.append(f"- Forecast risk: **{pred.get('risk_level')}** ({pred.get('failure_probability', 0) * 100:.1f}% failure probability)")
        sample = logs[logs["is_error"] == 1].sort_values("ts", ascending=False).head(8)
        return "\n".join(lines), sample[["timestamp", "service", "level", "raw_message"]] if not sample.empty else None

    terms = [t for t in re.findall(r"[a-z0-9_.\-/]+", q) if t not in STOPWORDS and len(t) > 2]
    if not terms:
        return "Try asking about a service, an error keyword (e.g. *timeout*, *ciod*, *instance*), the root cause, or time to failure.", None
    hits = np.zeros(len(logs), dtype=int)
    for t in terms:
        hits += logs["_search"].str.contains(re.escape(t), regex=True).to_numpy().astype(int)
    res = logs.assign(_hits=hits)
    res = res[res["_hits"] > 0]
    if res.empty:
        return f"No {ds_label} log lines matched {', '.join(f'`{t}`' for t in terms)}.", None
    res = res.sort_values(["_hits", "is_error", "ts"], ascending=[False, False, True])
    by_svc = res["service"].value_counts().head(3)
    lines = [
        f"Found **{len(res):,}** {ds_label} log lines matching {', '.join(f'`{t}`' for t in terms)}"
        f" — **{int(res['is_error'].sum()):,}** of them are errors.",
        "- Top services: " + ", ".join(f"`{s}` ({c:,})" for s, c in by_svc.items()),
        f"- Spanning `{str(res['ts'].min())[:19]}` → `{str(res['ts'].max())[:19]}`",
    ]
    return "\n".join(lines), res.head(25)[["timestamp", "service", "level", "raw_message"]]


def ask(question: str, ds: str, ds_label: str, data: Dict[str, Any], logs: pd.DataFrame,
        anomalies: List[Dict[str, Any]], rca: Dict[str, Any]) -> Dict[str, Any]:
    if p4_agents is not None and hasattr(p4_agents, "ask_logs"):
        try:
            res = p4_agents.ask_logs(question, ds)
            text = res.get("answer") if isinstance(res, dict) else str(res)
            return {"role": "assistant", "content": text or "(empty response)", "source": "p4_agents · LangGraph"}
        except Exception as exc:  # fall through to local search
            note = f"p4_agents.ask_logs failed ({exc}); answered locally."
        else:
            note = ""
    else:
        note = ""
    text, df = fallback_answer(question, ds, ds_label, data, logs, anomalies, rca)
    return {
        "role": "assistant",
        "content": text,
        "table": df.to_dict("records") if df is not None else None,
        "source": note or "Local pandas search over unified_logs.csv",
    }


