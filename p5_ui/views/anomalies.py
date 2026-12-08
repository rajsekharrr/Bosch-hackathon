"""03 · Anomalies: early warning signals, spike suppression, validation metrics, and live replay."""

from collections import Counter
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core as K

C = K.C
ctx = K.context(st.session_state.get("dataset") or "OpenStack")
anoms_all = ctx["anoms_all"]
anoms_suppressed = ctx["anoms_suppressed"]
anoms_raw = ctx["anoms_raw"]
eval_ds = ctx["eval_ds"]

if anoms_all:
    worst = max(anoms_all, key=lambda a: a["severity_score"])
    lede = (
        f'<b>{len(anoms_all)}</b> windows broke from the normal error baseline, and '
        f'<b>{len(anoms_suppressed)}</b> zero-error traffic spike(s) were suppressed. '
        f'The worst confirmed anomaly, at <b>{pd.to_datetime(worst["time_bucket"]):%d %b %H:%M}</b>, '
        f'scored <b>{worst["severity_score"]:.1f}</b> of 100.'
    )
else:
    lede = f"No window broke from the normal error baseline ({len(anoms_suppressed)} normal traffic spike(s) suppressed)."
K.page_head("03", "Early warning signals", lede)
if not ctx["anoms_live"]:
    K.fallback_note("anomalies.json", "these windows come from a rolling z-score on metrics_5min.csv, without evidence logs.")

# ---------------------------------------------------------------------------
# Live Incident Replay Simulator
# ---------------------------------------------------------------------------
top_col1, top_col2 = st.columns([1.4, 2.6], vertical_alignment="center")
with top_col1:
    replay_clicked = st.button("Simulate Live Incident Stream", key=f"live_replay_{ctx['ds']}", use_container_width=True)
with top_col2:
    st.caption("Streams 5-minute telemetry windows progressively (`0.25s`/bucket) to demonstrate real-time early-warning triggering.")

trigger_replay = replay_clicked or st.session_state.pop("_trigger_live_replay", False)
if trigger_replay and not ctx["metrics"].empty:
    mb_stream = ctx["metrics"].sort_values("time_bucket").reset_index(drop=True)
    confirmed_set = {pd.to_datetime(a["time_bucket"]): a for a in anoms_all}
    suppressed_set = {pd.to_datetime(a["time_bucket"]): a for a in anoms_suppressed}

    alert_slot = st.empty()
    kpi_slot = st.empty()
    chart_slot = st.empty()
    summary_slot = st.empty()

    seen_confirmed = []
    seen_suppressed = []
    for idx in range(len(mb_stream)):
        sub = mb_stream.iloc[: idx + 1]
        cur = mb_stream.iloc[idx]
        cur_t = pd.to_datetime(cur["time_bucket"])

        if cur_t in confirmed_set:
            anom = confirmed_set[cur_t]
            seen_confirmed.append(anom)
            svcs_txt = ", ".join(anom.get("affected_services") or []) or "unknown service"
            alert_slot.error(
                f"EARLY WARNING TRIGGERED · {cur_t:%Y-%m-%d %H:%M} · "
                f"Severity {anom['severity_score']:.1f}/100 · Services: {svcs_txt}"
            )
        elif cur_t in suppressed_set:
            seen_suppressed.append(suppressed_set[cur_t])
            alert_slot.info(
                f"Normal Traffic Spike Suppressed · {cur_t:%Y-%m-%d %H:%M} · "
                f"{int(cur['total_logs']):,} logs with {int(cur['error_count'])} errors (no false alarm)."
            )
        else:
            alert_slot.success(
                f"Streaming window {idx + 1}/{len(mb_stream)} · {cur_t:%Y-%m-%d %H:%M} · "
                f"{int(cur['total_logs']):,} logs · {cur['error_rate'] * 100:.2f}% error rate"
            )

        with kpi_slot.container():
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Windows Processed", f"{idx + 1} / {len(mb_stream)}")
            s2.metric("Current Error Rate", f"{cur['error_rate'] * 100:.2f}%")
            s3.metric("Confirmed Early Warnings", str(len(seen_confirmed)))
            s4.metric("Suppressed Normal Spikes", str(len(seen_suppressed)))

        fig_live = go.Figure()
        xl = sub["time_bucket"].dt.strftime("%d %b %H:%M")
        fig_live.add_trace(go.Bar(x=xl, y=sub["total_logs"], name="Log Volume", marker_color=C["bar"]))
        fig_live.add_trace(go.Scatter(x=xl, y=sub["error_rate"] * 100, name="Error Rate %", yaxis="y2",
                                      mode="lines+markers", line=dict(color=C["accent"], width=2)))
        if seen_confirmed:
            c_ts = [pd.to_datetime(a["time_bucket"]) for a in seen_confirmed]
            c_sub = sub[sub["time_bucket"].isin(c_ts)]
            if not c_sub.empty:
                fig_live.add_trace(go.Scatter(
                    x=c_sub["time_bucket"].dt.strftime("%d %b %H:%M"),
                    y=c_sub["error_rate"] * 100,
                    yaxis="y2", mode="markers", name="Confirmed Anomaly",
                    marker=dict(symbol="diamond", size=12, color=C["red"]),
                ))
        K.base_layout(
            fig_live, height=280,
            xaxis=dict(type="category", showgrid=False),
            yaxis=dict(title="Logs", gridcolor=C["line_soft"]),
            yaxis2=dict(title="Error Rate %", overlaying="y", side="right", showgrid=False, rangemode="tozero"),
        )
        chart_slot.plotly_chart(fig_live, width="stretch", config={"displayModeBar": False}, key=f"live_chart_{ctx['ds']}_{idx}")
        time.sleep(0.25)

    pred = ctx["pred"] or {}
    ttf = pred.get("time_to_failure_minutes")
    ttf_txt = f"~{ttf:.0f} minutes" if isinstance(ttf, (int, float)) else "Not projected (trajectory recovering/flat)"
    rca = ctx["rca"]
    roots_txt = ", ".join(rca.get("root_cause_services") or []) or ctx["at_risk"]
    edges_cnt = len(rca.get("edges", []))
    with summary_slot.container():
        st.success(
            f"Stream Complete ({len(mb_stream)} windows) — **Risk:** {ctx['risk']} "
            f"({pred.get('failure_probability', 0) * 100:.1f}%) · **Time-to-Failure:** {ttf_txt} · "
            f"**Root Cause Service(s):** `{roots_txt}` ({edges_cnt} propagation edge(s))"
        )

# ---------------------------------------------------------------------------
# Model Validation Metrics & Spike Suppression KPIs
# ---------------------------------------------------------------------------
K.h2("Model Validation Metrics (Precision / Recall / F1)",
     "Quantitative detection accuracy against ground-truth incident windows and false-alarm suppression.")
m1, m2, m3, m4, m5 = st.columns(5)
if eval_ds and eval_ds.get("ground_truth_incident_windows", 0) > 0:
    m1.metric("Precision", f"{eval_ds.get('precision', 0.0):.2%}")
    m2.metric("Recall", f"{eval_ds.get('recall', 0.0):.2%}")
    m3.metric("F1-Score", f"{eval_ds.get('f1_score', 0.0):.2%}")
    m4.metric("False-Positive Rate", f"{eval_ds.get('false_positive_rate', 0.0):.2%}")
    m5.metric("Suppressed False-Positive Spikes", str(eval_ds.get("normal_spikes_suppressed", len(anoms_suppressed))))
    st.caption(
        f"Confusion matrix on {eval_ds.get('total_windows_evaluated', 0)} windows: "
        f"TP={eval_ds.get('tp', 0)} · FP={eval_ds.get('fp', 0)} · TN={eval_ds.get('tn', 0)} · FN={eval_ds.get('fn', 0)}"
    )
    observed = eval_ds.get("observable_error_window_agreement")
    if observed:
        st.markdown("**Separate measure: agreement with windows that contain real errors** (not the supplied labels)")
        o1, o2, o3, _, _ = st.columns(5)
        o1.metric("Precision (errors)", f"{observed.get('precision', 0.0):.2%}")
        o2.metric("Recall (errors)", f"{observed.get('recall', 0.0):.2%}")
        o3.metric("F1-Score (errors)", f"{observed.get('f1_score', 0.0):.2%}")
        if eval_ds.get("evaluation_note"):
            st.caption(eval_ds["evaluation_note"])
else:
    m1.metric("Confirmed Anomalies", str(len(anoms_all)))
    m2.metric("Suppressed False-Positive Spikes", str(len(anoms_suppressed)))
    m3.metric("Precision", "n/a (unlabeled)")
    m4.metric("Recall", "n/a (unlabeled)")
    m5.metric("F1-Score", "n/a (unlabeled)")
    st.caption("Uploaded log has no ground-truth `label` column — Precision/Recall/F1 apply to labeled datasets (e.g., BGL, OpenStack, or CSVs with a `label` column).")

# ---------------------------------------------------------------------------
# Timeline / Severity Chart + Status Filter
# ---------------------------------------------------------------------------
st.session_state.setdefault("min_sev", 0)
min_sev = st.slider("Show confirmed anomalies with severity of at least", 0, 100, step=5, key="min_sev")
show_suppressed = st.checkbox("Include Suppressed Normal Traffic Spikes in chart & table", value=True, key=f"show_supp_{ctx['ds']}")

confirmed_filtered = sorted([a for a in anoms_all if a["severity_score"] >= min_sev], key=lambda a: -a["severity_score"])
displayed_records = confirmed_filtered + (anoms_suppressed if show_suppressed else [])

chart, side = st.columns([2.4, 1], gap="large")
with chart:
    if anoms_raw:
        fig = go.Figure()
        if anoms_all:
            ad = pd.DataFrame(anoms_all)
            ad["t"] = pd.to_datetime(ad["time_bucket"])
            ad = ad.sort_values("t")
            ad["band"], _ = zip(*ad["severity_score"].map(K.severity_band))
            ad["shown"] = ad["severity_score"] >= min_sev
            xs, ys = [], []
            for t, s in zip(ad["t"], ad["severity_score"]):
                xs += [t, t, None]
                ys += [0, s, None]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C["line"], width=1.5),
                                     hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(
                x=ad["t"], y=ad["severity_score"], mode="markers", name="Confirmed Anomaly",
                marker=dict(size=13, color=C["red"], opacity=[1 if s else 0.25 for s in ad["shown"]],
                            line=dict(color=C["card"], width=1.5)),
                customdata=list(zip(ad["band"], ad["affected_services"].map(lambda s: ", ".join(s) or "—"))),
                hovertemplate="<b>Confirmed Anomaly</b> · %{x|%d %b %H:%M}<br>severity %{y:.1f} · %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
            ))
        if show_suppressed and anoms_suppressed:
            sd = pd.DataFrame(anoms_suppressed)
            sd["t"] = pd.to_datetime(sd["time_bucket"])
            sd = sd.sort_values("t")
            fig.add_trace(go.Scatter(
                x=sd["t"], y=sd["severity_score"], mode="markers", name="Normal Traffic Spike (Suppressed)",
                marker=dict(symbol="circle-open", size=12, color=C["green"], line=dict(color=C["green"], width=2.5)),
                customdata=sd["affected_services"].map(lambda s: ", ".join(s) or "—"),
                hovertemplate="<b>Normal Traffic Spike (Suppressed)</b> · %{x|%d %b %H:%M}<br>severity %{y:.1f}<br>%{customdata}<extra></extra>",
            ))
        fig.add_hline(y=min_sev, line=dict(color=C["accent"], width=1, dash="dot"),
                      annotation_text=f"filter ≥ {min_sev}", annotation_font=dict(size=11, color=C["accent"]),
                      annotation_position="top left")
        K.base_layout(fig, height=320, margin=dict(l=4, r=4, t=28, b=4),
                      yaxis=dict(range=[-4, 105], title=dict(text="severity", font=dict(size=11)), gridcolor=C["line_soft"]),
                      xaxis=dict(showgrid=False, linecolor=C["line"]))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"lolli_{ctx['ds']}")
with side:
    bands = Counter(K.severity_band(a["severity_score"])[0] for a in confirmed_filtered)
    svc = Counter(s for a in confirmed_filtered for s in a.get("affected_services") or [])
    K.facts([
        ("Confirmed Shown", f"{len(confirmed_filtered)} of {len(anoms_all)}", False),
        ("Suppressed Spikes", str(len(anoms_suppressed)), False),
    ] + [(b, str(bands.get(b, 0)), False) for b in ("Critical", "High", "Medium", "Low")])
    if svc:
        st.markdown('<div class="muted" style="margin:16px 0 4px">Services hit</div>'
                    + "".join(f'<div class="row"><span class="n">{K.esc(s)}</span><span class="k">{n}×</span></div>'
                              for s, n in svc.most_common(4)), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Early Warning Signals Table + Verbatim Log Evidence
# ---------------------------------------------------------------------------
K.h2("Early Warning Signals & Verbatim Evidence",
     "Confirmed anomalies (red) vs. suppressed zero-error traffic bursts (green), with 3 exact raw_message snippets.")
if not displayed_records:
    K.note("Nothing at this filter threshold. Lower the slider or enable suppressed spikes above.")
else:
    table_rows = [
        {
            "Status": r.get("status", "Confirmed Anomaly"),
            "Time Bucket": r["time_bucket"],
            "Severity": r["severity_score"],
            "Affected Services": ", ".join(r.get("affected_services") or []) or "—",
            "Reason": r.get("reason", ""),
        }
        for r in displayed_records
    ]
    tbl_df = pd.DataFrame(table_rows)

    def _style_status(val: str) -> str:
        if val == "Normal Traffic Spike (Suppressed)":
            return f"color: {C['green']}; font-weight: 600;"
        return f"color: {C['red']}; font-weight: 600;"

    st.dataframe(
        tbl_df.style.map(_style_status, subset=["Status"]),
        width="stretch",
        hide_index=True,
    )

for a in displayed_records:
    status = a.get("status", "Confirmed Anomaly")
    is_supp = status == "Normal Traffic Spike (Suppressed)"
    band = "Suppressed" if is_supp else K.severity_band(a["severity_score"])[0]
    badge_color = C["green"] if is_supp else C["red"]
    svcs = ", ".join(a.get("affected_services") or []) or "unattributed"
    t = pd.to_datetime(a["time_bucket"])
    prefix = "🟢 [Suppressed]" if is_supp else "🔴 [Confirmed]"
    with st.expander(f"{prefix} **{a['severity_score']:.1f}**  {band}  ·  {t:%d %b %Y %H:%M}  ·  {svcs}"):
        st.markdown(
            f'<div style="color:{badge_color};font-weight:600;margin-bottom:4px">{K.esc(status)}</div>'
            f'<div class="muted" style="margin-bottom:8px">{K.esc(a.get("reason", ""))}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            "".join(
                f'<div class="log" style="--lc:{badge_color}">{K.esc(l)}</div>'
                for l in (a.get("evidence_logs") or [])[:3]
            ) or '<div class="note">No evidence snippets attached.</div>',
            unsafe_allow_html=True,
        )
