"""04 · Root cause: the service graph and the order things broke in."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core as K

C = K.C
ctx = K.context(st.session_state.get("dataset") or "OpenStack")
rca, g = ctx["rca"], ctx["graph"]
nodes = rca.get("nodes", [])
node_map = {n["id"]: n for n in nodes}
roles = {n["id"]: K.node_role(n, g) for n in nodes}
props = [i for i, r in roles.items() if r == "propagator"]
victims = [i for i, r in roles.items() if r == "victim"]

if ctx["at_risk"] != "—" and not rca.get("edges"):
    lede = (f'<b>{K.esc(ctx["at_risk"])}</b> is the root-cause service. '
            'No downstream cascade was established from the available error evidence.')
elif ctx["at_risk"] != "—":
    lede = (f'<b>{K.esc(ctx["at_risk"])}</b> logged the first error. '
            f'{len(props)} service{"s" if len(props) != 1 else ""} passed the failure on and '
            f'{len(victims)} showed knock-on errors, across <b>{len(rca.get("edges", []))}</b> correlated links.')
else:
    lede = "No erroring services were found for this dataset."
K.page_head("04", "Root cause", lede)
if not ctx["rca_live"]:
    K.fallback_note("rca_graph.json", "nodes come from per-service error counts in unified_logs.csv, with the earliest "
                                      "failing service marked as the suspect and no propagation links.")
if not nodes:
    st.stop()

order = ["root_cause", "propagator", "victim", "service"]
cols_by_role: Dict[str, List[str]] = {r: [] for r in order}
for n in sorted(nodes, key=lambda n: str(n.get("first_error_time", ""))):
    cols_by_role[roles[n["id"]]].append(n["id"])
used = [r for r in order if cols_by_role[r]]
pos: Dict[str, Tuple[float, float]] = {}
for xi, r in enumerate(used):
    ids = cols_by_role[r]
    for yi, nid in enumerate(ids):
        pos[nid] = (xi * 1.15, ((len(ids) - 1) / 2 - yi) * 1.25)

fig = go.Figure()
annotations = []
mid_x, mid_y, mid_txt = [], [], []
maxw = max([float(e.get("weight", 1)) for e in rca.get("edges", [])] or [1])
for e in rca.get("edges", []):
    if e["source"] not in pos or e["target"] not in pos:
        continue
    (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
    dx, dy = x1 - x0, y1 - y0
    length = max(np.hypot(dx, dy), 1e-6)
    bend = 0.32 if abs(dx) < 1e-6 else 0.10
    cx, cy = (x0 + x1) / 2 - dy / length * bend * length, (y0 + y1) / 2 + dx / length * bend * length
    t = np.linspace(0, 1, 30)
    bx = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
    by = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1
    w = float(e.get("weight", 1))
    width = 0.8 + 2.4 * w / maxw
    ecol = K.ROLE_COLOR[roles.get(e["source"], "service")]
    fig.add_trace(go.Scatter(x=bx, y=by, mode="lines", hoverinfo="skip", showlegend=False,
                             line=dict(color=ecol, width=width), opacity=0.4))
    annotations.append(dict(x=bx[-4], y=by[-4], ax=bx[-7], ay=by[-7], xref="x", yref="y", axref="x", ayref="y",
                            showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=max(1.0, width * 0.6),
                            arrowcolor=ecol, opacity=0.7, text=""))
    mid_x.append(bx[15])
    mid_y.append(by[15])
    ev_txt = K.esc(str(e.get("evidence_snippet", "") or "")[:220])
    ev_txt = "<br>".join(ev_txt[i:i + 80] for i in range(0, len(ev_txt), 80))
    lag = e.get("avg_lag_sec")
    mid_txt.append(
        f"<b>{K.esc(e['source'])} → {K.esc(e['target'])}</b><br>{K.esc(e.get('relation', 'propagates_to'))} · weight {w:g}"
        + (f"<br>average lag {float(lag):.1f}s" if lag is not None else "")
        + (f"<br><span style='color:{C['muted']}'>{ev_txt}</span>" if ev_txt else "")
    )
if mid_x:
    fig.add_trace(go.Scatter(x=mid_x, y=mid_y, mode="markers", showlegend=False,
                             marker=dict(size=6, color=C["card"], line=dict(color=C["faint"], width=1)),
                             hovertext=mid_txt, hoverinfo="text"))

maxe = max([n.get("error_count", 0) for n in nodes] or [1]) or 1
for r in used:
    ids = cols_by_role[r]
    ns = [node_map[i] for i in ids]
    fig.add_trace(go.Scatter(
        x=[pos[i][0] for i in ids], y=[pos[i][1] for i in ids], mode="markers", name=K.ROLE_LABEL[r],
        marker=dict(size=[18 + 26 * np.sqrt(n.get("error_count", 0) / maxe) for n in ns], color=K.ROLE_COLOR[r],
                    line=dict(color=C["card"], width=2)),
        hovertext=[f"<b>{K.esc(n['id'])}</b><br>{K.ROLE_LABEL[r]} · {n.get('error_count', 0):,} errors"
                   f"<br>severity {float(n.get('severity', 0)):.2f}<br>first error {K.esc(str(n.get('first_error_time', '—'))[:19])}"
                   for n in ns],
        hoverinfo="text",
    ))
xs = [p[0] for p in pos.values()]
ys = [p[1] for p in pos.values()]
for xi, r in enumerate(used):
    annotations.append(dict(x=xi * 1.15, y=max(ys) + 0.62, text=K.ROLE_LABEL[r], showarrow=False,
                            font=dict(size=14, color=K.ROLE_COLOR[r], family="Source Serif 4, Georgia, serif")))
for nid, (x, y) in pos.items():
    short = nid if len(nid) <= 30 else "…" + nid[-29:]
    annotations.append(dict(x=x, y=y, yshift=-30, text=short, showarrow=False, bgcolor=C["label_bg"],
                            font=dict(size=11, color=C["text"], family="IBM Plex Mono, monospace")))
K.base_layout(fig, height=max(400, 120 * max(len(v) for v in cols_by_role.values()) + 110),
              annotations=annotations, dragmode="pan", showlegend=False,
              xaxis=dict(visible=False, range=[min(xs) - 0.6, max(xs) + 0.6]),
              yaxis=dict(visible=False, range=[min(ys) - 0.9, max(ys) + 0.8]))

gcol, dcol = st.columns([2.3, 1], gap="large")
with gcol:
    K.h2("Propagation graph", "Columns run left to right in failure order. Hover a node, or a link's midpoint for its lag and evidence.")
    if not rca.get("edges"):
        K.note("No propagation links were found: these services failed independently.")
    st.plotly_chart(fig, width="stretch", key=f"rca_{ctx['ds']}",
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
with dcol:
    K.h2("Service detail")
    default_sel = (rca.get("root_cause_services") or [nodes[0]["id"]])[0]
    node_ids = [default_sel] + [n["id"] for n in nodes if n["id"] != default_sel]
    sel = st.selectbox("Service", node_ids, key=f"node_{ctx['ds']}")
    n = node_map.get(sel, {})
    r = roles.get(sel, "service")
    ins = [e["source"] for e in rca.get("edges", []) if e["target"] == sel]
    outs = [e["target"] for e in rca.get("edges", []) if e["source"] == sel]
    st.markdown(f'<div style="margin:4px 0 10px">{K.dot(K.ROLE_COLOR[r])}<b>{K.ROLE_LABEL[r]}</b></div>',
                unsafe_allow_html=True)
    K.facts([("Errors", f'{n.get("error_count", 0):,}', False), ("Severity", f'{float(n.get("severity", 0)):.2f}', False),
             ("First error", str(n.get("first_error_time", "—"))[:19], True)])
    st.markdown(f'<div class="muted" style="margin-top:12px"><b>Receives from:</b> {K.esc(", ".join(ins) or "nothing")}</div>'
                f'<div class="muted" style="margin-top:6px"><b>Passes to:</b> {K.esc(", ".join(outs) or "nothing")}</div>',
                unsafe_allow_html=True)

tl = rca.get("timeline_events", [])
if tl:
    K.h2("Order of events", f"{len(tl)} correlated events, earliest first.")
    td = pd.DataFrame(tl)
    td["t"] = pd.to_datetime(td["timestamp"], errors="coerce", format="mixed")
    td["sev"] = td["severity"].fillna("INFO") if "severity" in td else "INFO"
    sev_c = {"FATAL": C["red"], "ERROR": C["red"], "WARNING": C["amber"], "INFO": C["grey"]}
    ft = go.Figure()
    for sv, grp in td.groupby("sev"):
        ft.add_trace(go.Scatter(
            x=grp["t"], y=grp["service"], mode="markers", name=sv,
            marker=dict(size=10, color=sev_c.get(sv, C["grey"]), line=dict(color=C["card"], width=1)),
            hovertext=[K.esc(x)[:160] for x in grp["event"]], hovertemplate="%{x}<br>%{hovertext}<extra></extra>",
        ))
    K.base_layout(ft, height=90 + 42 * td["service"].nunique(),
                  yaxis=dict(gridcolor=C["line_soft"], tickfont=dict(family="IBM Plex Mono", size=11)),
                  xaxis=dict(gridcolor=C["line_soft"]))
    st.plotly_chart(ft, width="stretch", config={"displaylogo": False}, key=f"tl_{ctx['ds']}")
    sel_ev = td[td["service"] == sel].sort_values("t").head(3)
    if not sel_ev.empty:
        st.markdown(f'<div class="muted" style="margin:6px 0 2px">First events from {K.esc(sel)}</div>'
                    + "".join(f'<div class="log" style="--lc:{sev_c.get(s, C["grey"])}">{K.esc(str(ts)[:19])}  {K.esc(str(ev)[:200])}</div>'
                              for ts, s, ev in zip(sel_ev["timestamp"], sel_ev["sev"], sel_ev["event"])),
                    unsafe_allow_html=True)

adv_raw = ctx["data"].get("advisor")
rep = adv_raw.get(ctx["ds"]) if isinstance(adv_raw, dict) else None
if isinstance(rep, dict) and rep.get("agent_trace"):
    with st.expander("Agent Collaboration Trace (LangGraph Execution)", expanded=False):
        for idx, item in enumerate(rep["agent_trace"], 1):
            if isinstance(item, dict):
                st.markdown(
                    f"**Step {item.get('step', idx)} · `{item.get('agent', '')}`** "
                    f"(`{item.get('elapsed_ms', 0)} ms`): {item.get('handoff_summary', '')}"
                )
            else:
                st.markdown(f"- Step {idx}: `{item}`")
