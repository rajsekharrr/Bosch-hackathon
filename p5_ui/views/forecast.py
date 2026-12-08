"""05 · Forecast: failure probability, time to failure and service health."""

from typing import Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import core as K

C = K.C
ctx = K.context(st.session_state.get("dataset") or "OpenStack")
pred, metrics, logs, rca = ctx["pred"], ctx["metrics"], ctx["logs"], ctx["rca"]
prediction_eval = ctx.get("prediction_eval") or {}
risk_c = ctx["risk_c"]

if pred:
    prob = float(pred.get("failure_probability", 0.0))
    ttf = pred.get("time_to_failure_minutes")
    slope = pred.get("trend_slope")
    drivers = pred.get("drivers", [])
else:
    last = metrics.tail(12)
    prob = float(min(1.0, last["error_rate"].mean() * 10)) if not last.empty else 0.0
    ttf, slope = None, None
    drivers = ["Estimate: ten times the mean error rate of the last 12 windows."]

lede = f'Risk is <b style="color:{risk_c}">{K.esc(ctx["risk"].lower())}</b>, with a <b>{prob * 100:.1f}%</b> chance of failure. '
lede += (f"At the current trend the system fails in about <b>{ttf:.0f} minutes</b>." if isinstance(ttf, (int, float))
         else "No countdown is projected because the error trend over the last hour is flat or falling.")
K.page_head("05", "Failure forecast", lede)
if not pred:
    K.fallback_note("predictions.json", "this is a rough estimate from recent error rates, not the trend model.")

left, right = st.columns([1, 1.6], gap="large")
with left:
    st.markdown(f'<div class="fig" style="margin-top:22px">{prob * 100:.1f}%</div>'
                f'<div class="fig-l">probability of failure</div>', unsafe_allow_html=True)
    gauge = go.Figure(go.Indicator(
        mode="gauge", value=prob * 100,
        gauge=dict(
            shape="bullet", axis=dict(range=[0, 100], tickfont=dict(size=10, color=C["faint"])),
            bar=dict(color=risk_c, thickness=0.5), bgcolor=C["card"], borderwidth=0,
            steps=[dict(range=[i * 25, i * 25 + 25], color=c) for i, c in enumerate(C["steps"])],
        ),
    ))
    st.plotly_chart(K.base_layout(gauge, height=70, margin=dict(l=2, r=14, t=6, b=18)), width="stretch",
                    config={"displayModeBar": False})
    K.facts([
        ("Risk level", ctx["risk"].title(), False),
        ("Time to failure", f"{ttf:.0f} min" if isinstance(ttf, (int, float)) else "not projected", False),
        ("Trend slope per window", f"{slope:+.5f}" if isinstance(slope, (int, float)) else "—", False),
    ])

with right:
    K.h2("The last hour", "Error rate in the trailing 12 windows, with the fitted trend the forecast is based on.")
    tail = metrics.tail(12)
    if len(tail) >= 2:
        x = np.arange(len(tail))
        y = tail["error_rate"].to_numpy() * 100
        fit = np.polyval(np.polyfit(x, y, 1), x)
        ema = tail["error_rate"].ewm(span=4).mean().to_numpy() * 100
        labels = tail["time_bucket"].dt.strftime("%d %b %H:%M")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=labels, y=y, name="error rate", marker_color=C["bar"],
                             hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=labels, y=ema, name="moving average", mode="lines",
                                 line=dict(color=C["accent"], width=2), hovertemplate="EMA %{y:.2f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=labels, y=fit, name="linear trend", mode="lines",
                                 line=dict(color=risk_c, width=2, dash="dash"), hovertemplate="trend %{y:.2f}%<extra></extra>"))
        K.base_layout(fig, height=300, bargap=0.3,
                      xaxis=dict(type="category", showgrid=False, tickfont=dict(size=10), linecolor=C["line"],
                                 tickvals=list(labels.iloc[::3])),
                      yaxis=dict(title=dict(text="error rate %", font=dict(size=11)), gridcolor=C["line_soft"], rangemode="tozero"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"trend_{ctx['ds']}")
    st.markdown('<div class="muted" style="margin-top:4px">What drives the forecast</div><ul style="margin-top:6px">'
                + "".join(f"<li>{K.esc(d)}</li>" for d in drivers) + "</ul>", unsafe_allow_html=True)

node_map = {n["id"]: n for n in rca.get("nodes", [])}
services = sorted(set(logs["service"].dropna().unique()) | set(node_map))
err_counts = logs[logs["is_error"] == 1]["service"].value_counts()


def health(svc: str) -> Tuple[int, str, int]:
    n = node_map.get(svc, {})
    ec = int(n.get("error_count", err_counts.get(svc, 0)) or 0)
    if n.get("is_root_cause") or n.get("role") == "root_cause" or float(n.get("severity", 0)) >= 0.5:
        return 0, C["red"], ec
    if ec > 0:
        return 1, C["amber"], ec
    return 2, C["green"], ec


hs = sorted(((s, *health(s)) for s in services), key=lambda x: (x[1], -x[3]))
bad = [h for h in hs if h[1] < 2]
good = [h for h in hs if h[1] == 2]
K.h2("Service health", f"{len(bad)} of {len(hs)} services logged errors. Red: root cause or severe · amber: erroring · green: clean.")
c1, c2 = st.columns(2, gap="large")
half = (len(bad) + 1) // 2
for col, chunk in ((c1, bad[:half]), (c2, bad[half:])):
    col.markdown(
        '<div class="rows">' + "".join(
            f'<div class="row">{K.dot(colr)}<span class="n" title="{K.esc(s)}">{K.esc(s)}</span>'
            f'<span class="m">{K.ROLE_LABEL.get(node_map.get(s, {}).get("role", ""), "")}</span>'
            f'<span class="k">{ec:,} errors</span></div>' for s, _, colr, ec in chunk) + "</div>",
        unsafe_allow_html=True,
    )
if good:
    st.markdown(f'<div class="muted" style="margin-top:12px">{K.dot(C["green"])}{len(good)} clean: '
                f'{K.esc(", ".join(s for s, *_ in good))}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Historical forecast-quality backtest
# ---------------------------------------------------------------------------
K.h2("Prediction Backtest Quality", "Historical quality of a causal forecast, kept separate from the current live risk above.")
if not prediction_eval:
    K.note("prediction_metrics.json is not available yet. Run <code>python evaluation/prediction_metrics.py</code> to generate the backtest.")
elif prediction_eval.get("status") == "not_applicable":
    st.info(prediction_eval.get("reason") or "Not applicable: no future windows reached the defined failure threshold.")
else:
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Precision", f"{float(prediction_eval.get('precision', 0.0)):.2%}")
    q2.metric("Recall", f"{float(prediction_eval.get('recall', 0.0)):.2%}")
    q3.metric("F1 score", f"{float(prediction_eval.get('f1_score', 0.0)):.2%}")
    q4.metric("False-positive rate", f"{float(prediction_eval.get('false_positive_rate', 0.0)):.2%}")
    st.caption(
        f"Confusion matrix on {prediction_eval.get('windows_evaluated', 0)} eligible forecast windows: "
        f"TP={prediction_eval.get('tp', 0)} · FP={prediction_eval.get('fp', 0)} · "
        f"TN={prediction_eval.get('tn', 0)} · FN={prediction_eval.get('fn', 0)}"
    )

with st.expander("How the failure-prediction backtest is defined"):
    st.markdown(
        "**Predicted failure:** HIGH or CRITICAL risk calculated using only data available at that five-minute window.\n\n"
        "**Actual failure:** within the next 60 minutes, at least one five-minute window reaches a 10% error rate or 50 errors.\n\n"
        "Windows already at a failure threshold and the final 60 minutes of each dataset are excluded, because a complete future horizon is unavailable."
    )
