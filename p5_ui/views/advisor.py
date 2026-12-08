"""06 · Advisor: why it is happening and what to do next."""

import streamlit as st

import core as K

try:
    from p4_agents.validate import grounding_checks
except ImportError:
    grounding_checks = None

C = K.C
ctx = K.context(st.session_state.get("dataset") or "OpenStack")
adv_raw = ctx["data"]["advisor"]
report = adv_raw.get(ctx["ds"]) if isinstance(adv_raw, dict) else None
live = bool(report)
if live:
    why_html = K.esc(report.get("why_happening", ""))
else:
    report = K.heuristic_advisor(ctx["ds_label"], ctx["pred"], ctx["rca"], ctx["anoms_all"])
    why_html = report["why_happening"]  # assembled from escaped parts
acts = K.normalize_actions(report)
conf = float(report.get("confidence", 0) or 0)

K.page_head("06", "Why it is happening, and what to do",
            f'{len(acts)} recommended actions, ranked by priority. Overall confidence <b>{conf * 100:.0f}%</b>, '
            + ("from the P4 multi-agent advisor." if live else "from a rule-based reading of the graph and forecast."))
if not live:
    K.fallback_note("advisor_report.json", "this summary is built from the RCA graph, anomalies and forecast. "
                                           "It is replaced automatically once the P4 agents land.")

st.markdown(f'<div class="quote" style="margin-top:20px">{K.esc(report.get("summary", ""))}</div>', unsafe_allow_html=True)

left, right = st.columns([1.5, 1], gap="large")
with left:
    K.h2("Why")
    st.markdown(f'<div class="why">{why_html}</div>', unsafe_allow_html=True)
with right:
    K.h2("At a glance")
    K.facts([
        ("Suspected root cause", ctx["at_risk"], True),
        ("Risk level", ctx["risk"].title(), False),
        ("Cascade links", str(len(ctx["rca"].get("edges", []))) if ctx["rca"].get("edges") else "None established", False),
        ("Anomaly windows", str(len(ctx["anoms_all"])), False),
        ("Advisor confidence", f"{conf * 100:.0f}%", False),
    ])

K.h2("What to do next")
prio_c = {"P1": C["red"], "P2": C["amber"], "P3": C["accent"]}
st.markdown(
    f'<div style="border-top:1px solid {C["line"]}">' + "".join(
        f'<div class="act"><div class="i">{i:02d}</div><div class="t">{K.esc(a["action"])}</div>'
        f'<div><div class="p" style="color:{prio_c.get(str(a["priority"]), C["accent"])}">{K.esc(a["priority"])}</div>'
        f'<div class="c">{a["confidence"] * 100:.0f}% confidence</div>'
        f'<div class="bar"><i style="width:{max(0, min(100, a["confidence"] * 100)):.0f}%"></i></div>'
        f'<div class="c">recovery {K.esc(a["expected_recovery"])}</div></div></div>'
        for i, a in enumerate(acts, 1)) + "</div>",
    unsafe_allow_html=True,
)

if live and grounding_checks is not None:
    K.h2("Evidence checks")
    marks = {True: ("Pass", C["accent"]), False: ("Fail", C["red"]), None: ("Nothing to check", C["amber"])}
    st.markdown(
        "".join(
            f'<div class="row"><span class="n" style="flex:1">{K.esc(c["label"])}</span>'
            f'<span class="m">{K.esc(c["detail"])}</span>'
            f'<span class="k" style="min-width:110px;color:{marks[c["passed"]][1]}"><b>{marks[c["passed"]][0]}</b></span></div>'
            for c in grounding_checks(report, ctx["logs"], ctx["rca"])
        ),
        unsafe_allow_html=True,
    )
    st.markdown('<div class="muted" style="margin-top:8px">These checks confirm the advice is backed by the logs, '
                'not that it will fix the fault.</div>', unsafe_allow_html=True)

trace = report.get("agent_trace") or []
citations = report.get("evidence_citations") or []
if trace or citations:
    with st.expander("Agent Collaboration Trace (LangGraph Execution)", expanded=False):
        if trace:
            for idx, item in enumerate(trace, 1):
                if isinstance(item, dict):
                    step = item.get("step", idx)
                    agent = item.get("agent", f"agent_{idx}")
                    ms = item.get("elapsed_ms", 0)
                    summary_txt = item.get("handoff_summary", "")
                    st.markdown(
                        f'<div class="row">'
                        f'<span class="k" style="min-width:54px;text-align:left;color:{C["accent"]}">Step {step}</span>'
                        f'<span class="n" style="flex:0 0 210px"><b>{K.esc(agent)}</b></span>'
                        f'<span class="m" style="flex:1">{K.esc(summary_txt)}</span>'
                        f'<span class="k">{int(ms)} ms</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(f"- Step {idx}: `{K.esc(item)}`")
        if citations:
            st.markdown('<div class="muted" style="margin-top:12px"><b>Evidence chain citations</b></div>', unsafe_allow_html=True)
            st.markdown(
                "".join(f'<div class="log" style="--lc:{C["accent"]}">{K.esc(c)}</div>' for c in citations),
                unsafe_allow_html=True,
            )
