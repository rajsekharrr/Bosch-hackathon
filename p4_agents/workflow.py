"""P4: 4-agent LangGraph incident pipeline (Stretch Goal #5).

    log_analyst_agent -> anomaly_prediction_agent -> rca_correlator_agent -> advisor_agent

Each agent enriches a typed ``IncidentState``. The advisor uses Gemini or Groq
when an API key is configured and otherwise (or on any LLM failure) a
deterministic rule-based advisor, so the live demo cannot crash.

Output: ``data/processed/advisor_report.json`` keyed by lowercase dataset
(``"bgl"``, ``"openstack"``).

Run:  python p4_agents/workflow.py            # both datasets
      python p4_agents/workflow.py openstack  # one dataset (merged into the file)
"""

from __future__ import annotations

import operator
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional, TypedDict

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from p4_agents.data_sources import (  # noqa: E402
    DATASETS,
    display_name,
    find_log_citations,
    format_log_citation,
    load_advisor_reports,
    load_anomalies,
    load_evaluation,
    load_prediction,
    load_rca,
    logs_for,
    metrics_for,
    normalize_dataset,
    write_advisor_reports,
)
from p4_agents.llm import get_llm, invoke_json  # noqa: E402

MAX_ACTIONS = 5
TOP_ANOMALIES = 3
PRIORITY_ORDER = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class IncidentState(TypedDict, total=False):
    dataset: str
    display_name: str
    log_summary: Dict[str, Any]
    anomaly_summary: Dict[str, Any]
    rca_summary: Dict[str, Any]
    use_llm: bool
    report: Dict[str, Any]
    sources: Annotated[Dict[str, str], operator.or_]
    agent_trace: Annotated[List[Dict[str, Any]], operator.add]


def _fmt_pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"


def _fmt_ttf(minutes: Optional[float]) -> str:
    if minutes is None:
        return "no imminent failure projected (error trend stable or recovering)"
    return f"~{minutes:.0f} min to projected failure"


def _elapsed_ms(t0: float) -> int:
    return max(1, int(round((time.perf_counter() - t0) * 1000)))


# ---------------------------------------------------------------------------
# Node 1: Log analyst
# ---------------------------------------------------------------------------
def log_analyst_agent(state: IncidentState) -> IncidentState:
    t0 = time.perf_counter()
    ds = state["dataset"]
    m = metrics_for(ds)
    logs = logs_for(ds)

    error_buckets = m[m["error_count"] > 0]
    baseline = m[m["error_count"] == 0] if len(error_buckets) < len(m) else m
    spike = m.loc[m["error_rate"].idxmax()] if not m.empty else None
    err_logs = logs[(logs["is_error"] == 1)]

    summary = {
        "total_logs": int(len(logs)),
        "time_range": [str(logs["timestamp"].min()), str(logs["timestamp"].max())] if len(logs) else [],
        "buckets": int(len(m)),
        "error_buckets": int(len(error_buckets)),
        "total_errors": int(m["error_count"].sum()),
        "baseline": {
            "median_logs_per_bucket": float(baseline["total_logs"].median()) if len(baseline) else 0.0,
            "median_error_rate": float(baseline["error_rate"].median()) if len(baseline) else 0.0,
        },
        "spike": None
        if spike is None
        else {
            "time_bucket": str(spike["time_bucket"]),
            "error_rate": float(spike["error_rate"]),
            "error_count": int(spike["error_count"]),
            "total_logs": int(spike["total_logs"]),
        },
        "active_services": logs["service"].value_counts().head(8).to_dict(),
        "error_services": err_logs["service"].value_counts().to_dict(),
        "level_counts": logs["level"].value_counts().to_dict(),
    }
    peak_txt = f"peak error rate {_fmt_pct(summary['spike']['error_rate'])} at {summary['spike']['time_bucket']}" if summary["spike"] else "no error peak"
    handoff = (
        f"Profiled {summary['total_logs']:,} logs across {summary['buckets']} 5-min windows "
        f"({summary['total_errors']:,} errors, {peak_txt}) and handed baseline metrics to anomaly_prediction_agent."
    )
    return {
        "log_summary": summary,
        "sources": {"metrics": "metrics_5min.csv"},
        "agent_trace": [{"step": 1, "agent": "log_analyst_agent", "elapsed_ms": _elapsed_ms(t0), "handoff_summary": handoff}],
    }


# ---------------------------------------------------------------------------
# Node 2: Anomaly + prediction synthesizer
# ---------------------------------------------------------------------------
def anomaly_prediction_agent(state: IncidentState) -> IncidentState:
    t0 = time.perf_counter()
    ds = state["dataset"]
    all_anomalies, anom_src = load_anomalies(ds)
    prediction, pred_src = load_prediction(ds)

    anomalies = [a for a in all_anomalies if str(a.get("status", "Confirmed Anomaly")) != "Normal Traffic Spike (Suppressed)"]
    suppressed = [a for a in all_anomalies if str(a.get("status", "")) == "Normal Traffic Spike (Suppressed)"]

    ranked = sorted(anomalies, key=lambda a: float(a.get("severity_score", 0.0)), reverse=True)
    prob = prediction.get("failure_probability")
    summary = {
        "anomaly_count": len(anomalies),
        "suppressed_spikes_count": len(suppressed),
        "max_severity": float(ranked[0]["severity_score"]) if ranked else 0.0,
        "first_anomaly": min((a["time_bucket"] for a in anomalies), default=None),
        "last_anomaly": max((a["time_bucket"] for a in anomalies), default=None),
        "top_anomalies": ranked[:TOP_ANOMALIES],
        "affected_services": sorted({s for a in anomalies for s in a.get("affected_services", [])}),
        "risk_level": str(prediction.get("risk_level", "LOW")).upper(),
        "failure_probability": float(prob) if prob is not None else None,
        "time_to_failure_minutes": prediction.get("time_to_failure_minutes"),
        "trend_slope": prediction.get("trend_slope"),
        "drivers": prediction.get("drivers", []),
    }
    handoff = (
        f"Confirmed {len(anomalies)} anomaly window(s) (suppressed {len(suppressed)} benign traffic spike(s)); "
        f"assessed {summary['risk_level']} risk ({_fmt_pct(summary['failure_probability'])}) and handed off to rca_correlator_agent."
    )
    return {
        "anomaly_summary": summary,
        "sources": {"anomalies": anom_src, "predictions": pred_src},
        "agent_trace": [{"step": 2, "agent": "anomaly_prediction_agent", "elapsed_ms": _elapsed_ms(t0), "handoff_summary": handoff}],
    }


# ---------------------------------------------------------------------------
# Node 3: RCA correlator
# ---------------------------------------------------------------------------
def rca_correlator_agent(state: IncidentState) -> IncidentState:
    t0 = time.perf_counter()
    ds = state["dataset"]
    rca, rca_src = load_rca(ds)

    nodes = rca.get("nodes", [])
    roots = list(rca.get("root_cause_services", [])) or [n["id"] for n in nodes if n.get("is_root_cause")]
    edges = sorted(rca.get("edges", []), key=lambda e: float(e.get("weight", 0)), reverse=True)
    timeline = sorted(rca.get("timeline_events", []), key=lambda e: str(e.get("timestamp", "")))
    root_set = set(roots)
    cascade = [e for e in edges if e.get("source") in root_set] or edges
    affected = list(dict.fromkeys(e.get("target") for e in cascade if e.get("target") not in root_set))

    summary = {
        "root_cause_services": roots,
        "nodes": [
            {k: n.get(k) for k in ("id", "role", "error_count", "severity", "first_error_time", "is_root_cause")}
            for n in sorted(nodes, key=lambda n: str(n.get("first_error_time", "")))
        ],
        "cascade_edges": [
            {k: e.get(k) for k in ("source", "target", "weight", "relation", "avg_lag_sec", "evidence_snippet")}
            for e in cascade[:5]
        ],
        "affected_services": affected,
        "first_events": timeline[:5],
        "failure_order": [n["id"] for n in sorted(nodes, key=lambda n: str(n.get("first_error_time", "~")))],
    }
    root_txt = ", ".join(roots) if roots else "none"
    handoff = (
        f"Traced {len(nodes)} erroring service(s) across {len(edges)} cascade edge(s); "
        f"isolated root cause [{root_txt}] and handed evidence graph to advisor_agent."
    )
    return {
        "rca_summary": summary,
        "sources": {"rca_graph": rca_src},
        "agent_trace": [{"step": 3, "agent": "rca_correlator_agent", "elapsed_ms": _elapsed_ms(t0), "handoff_summary": handoff}],
    }


# ---------------------------------------------------------------------------
# Node 4: Advisor (LLM + deterministic fallback)
# ---------------------------------------------------------------------------
# (regex over error-level log lines, action, priority, confidence, signal that confirms recovery)
# A rule fires only when a real log line matches, and that line is cited in the action.
ACTION_RULES = [
    (
        r"failed to read message prefix on control stream|CioStream socket",
        "Inspect compute-node <-> I/O-node control-stream connectivity for ciod; restart ciod on an affected node "
        "only after verifying the broken stream.",
        "HIGH", 85, "no new control-stream errors appear",
    ),
    (
        r"invalid or missing program image|ciod: Error loading",
        "Verify that the job executable named in the error exists and is readable, then resubmit the job with a "
        "corrected path.",
        "HIGH", 90, "no new program-load errors appear after resubmission",
    ),
    (
        r"chdir\(.*\) failed",
        "Verify that the job working directory exists and is mounted on the I/O node before relaunching.",
        "MEDIUM", 75, "no new chdir failures appear",
    ),
    (
        r"TLB error|parity error|machine check",
        "Run hardware diagnostics on the nodes raising kernel TLB/parity interrupts; drain a node only after the "
        "fault is verified.",
        "HIGH", 70, "the checked nodes raise no repeat interrupts",
    ),
    (
        r"_run_image_cache_manager_pass",
        "Inspect the traceback of the failing nova image-cache periodic task on the compute host.",
        "HIGH", 80, "the next image-cache pass completes without this error",
    ),
    (
        r"InvalidDiskInfo|qemu-img failed",
        "Verify the instance disk file named in the qemu-img error (exists, readable, valid image) before changing "
        "or restarting anything.",
        "HIGH", 80, "no new InvalidDiskInfo errors appear",
    ),
    (
        r"Insufficient compute resources|No valid host",
        "Verify free memory, disk and vCPU on the reporting compute host; rebalance or add capacity only if the "
        "shortage is confirmed.",
        "HIGH", 75, "new resource claims succeed",
    ),
    (
        r"failed to spawn",
        "Inspect the failed instance launches and retry them only after the upstream error is cleared.",
        "MEDIUM", 70, "new instances spawn without errors",
    ),
]


def _error_logs(dataset: str):
    logs = logs_for(dataset)
    return logs[logs["is_error"] == 1].sort_values("timestamp", kind="stable")


def _cite_ref(row) -> str:
    return f"{row['log_id']} at {str(row['timestamp'])[:19]}, {row['service']}"


def _action(text: str, priority: str, confidence: int, recovery_signal: str) -> Dict[str, Any]:
    return {
        "action": text,
        "priority": priority,
        "confidence": confidence,
        "expected_recovery": f"Time not estimated from logs; confirmed when {recovery_signal}",
    }


def _rule_based_actions(state: IncidentState) -> List[Dict[str, Any]]:
    a, r = state["anomaly_summary"], state["rca_summary"]
    errors = _error_logs(state["dataset"])
    actions: List[Dict[str, Any]] = []
    for pattern, text, priority, conf, signal in ACTION_RULES:
        hits = errors[errors["raw_message"].str.contains(pattern, case=False, regex=True)]
        if len(hits):
            actions.append(_action(f"{text} [Evidence: {_cite_ref(hits.iloc[0])}]", priority, conf, signal))

    risk = a["risk_level"]
    urgent = risk in {"HIGH", "CRITICAL"}
    roots = r["root_cause_services"]
    root_txt = ", ".join(roots) or "the monitored services"
    root_errors = errors[errors["service"].isin(roots)]
    if not actions and len(root_errors):
        actions.append(_action(
            f"Inspect the first error from {root_txt} and verify the failing operation before any restart. "
            f"[Evidence: {_cite_ref(root_errors.iloc[0])}]",
            "HIGH" if urgent else "MEDIUM", 60, "this service logs no new errors",
        ))
    actions.sort(key=lambda x: (PRIORITY_ORDER[x["priority"]], -x["confidence"]))

    closing: List[Dict[str, Any]] = []
    if urgent:
        driver = a["drivers"][0] if a["drivers"] else "predictions.json"
        closing.append(_action(
            f"Alert the on-call owner of {root_txt}: predicted risk is {risk}. [Evidence: {driver}]",
            "HIGH", 85, "the risk level drops below HIGH",
        ))
    if a["anomaly_count"] or len(errors):
        basis = f"{a['anomaly_count']} anomaly window(s), failure probability {_fmt_pct(a['failure_probability'])}"
    else:
        basis = "no errors or anomalies observed"
    closing.append(_action(
        f"Monitor the error rate of {root_txt} over the next 12 five-minute windows. [Evidence: {basis}]",
        "MEDIUM" if urgent or risk == "MEDIUM" else "LOW", 80, "the error rate stays at baseline",
    ))
    combined = actions[: MAX_ACTIONS - len(closing)] + closing
    combined.sort(key=lambda x: (PRIORITY_ORDER[x["priority"]], -x["confidence"]))
    return combined


def cascade_statement(name: str, rca: Dict[str, Any]) -> str:
    """Describe propagation, claiming only what the RCA edges support."""
    edges = rca["cascade_edges"]
    if edges:
        hops = "; ".join(
            f"{e['source']} -> {e['target']}"
            + (f" (avg lag {e['avg_lag_sec']:.0f}s)" if isinstance(e.get("avg_lag_sec"), (int, float)) else "")
            for e in edges[:3]
        )
        return f"Correlated cascade: {hops}."
    text = f"No downstream cascade was established from the available {name} error evidence."
    others = [s for s in rca["failure_order"] if s not in rca["root_cause_services"]]
    if others:
        text += f" {', '.join(others[:4])} also logged errors, but no link to the root cause is shown."
    return text


def _confidence(state: IncidentState) -> float:
    src = state.get("sources", {})
    score = 0.55
    score += 0.1 if not src.get("anomalies", "").startswith("fallback") else 0.0
    score += 0.05 if not src.get("predictions", "").startswith("fallback") else 0.0
    score += 0.1 if not src.get("rca_graph", "").startswith("fallback") else 0.0
    score += 0.05 if state["rca_summary"]["cascade_edges"] else 0.0
    score += 0.05 if state["anomaly_summary"]["anomaly_count"] > 0 else 0.0
    return round(min(score, 0.95), 2)


def _rule_based_report(state: IncidentState) -> Dict[str, Any]:
    name = state["display_name"]
    ls, a, r = state["log_summary"], state["anomaly_summary"], state["rca_summary"]
    spike = ls["spike"] or {}
    roots = r["root_cause_services"]

    if not ls["total_errors"] and not a["anomaly_count"]:
        summary = (
            f"{name}: {ls['total_logs']:,} logs over {ls['buckets']} five-minute windows with no error events and "
            f"no confirmed anomalies. No incident is indicated. Risk is {a['risk_level']}."
        )
    else:
        summary = (
            f"{name}: {ls['total_logs']:,} logs over {ls['buckets']} five-minute windows; {ls['total_errors']:,} errors in "
            f"{ls['error_buckets']} windows. P2 flagged {a['anomaly_count']} anomalies (max severity {a['max_severity']:.1f}/100"
            + (f", first at {a['first_anomaly']}" if a["first_anomaly"] else "")
            + f"). Peak error rate {_fmt_pct(spike.get('error_rate'))} at {spike.get('time_bucket', 'n/a')} vs baseline "
            f"{_fmt_pct(ls['baseline']['median_error_rate'])}. Risk is {a['risk_level']} "
            f"({_fmt_pct(a['failure_probability'])} failure probability; {_fmt_ttf(a['time_to_failure_minutes'])})."
        )

    if roots:
        why_parts = [f"The evidence-backed root-cause service is {', '.join(roots)}."]
        events = [e for e in r["first_events"] if e.get("service") in roots] or r["first_events"]
        if events:
            ev = events[0]
            why_parts.append(
                f"First evidence: [{ev.get('timestamp')}] ({ev.get('severity', ev.get('level', 'n/a'))}) "
                f"{ev.get('service')}: {str(ev.get('event', ''))[:160]}."
            )
        why_parts.append(cascade_statement(name, r))
    else:
        why_parts = ["No root-cause service was identified from the available evidence."]
    if a["drivers"]:
        why_parts.append(f"Trend: {a['drivers'][min(2, len(a['drivers']) - 1)]}")
    return {
        "summary": summary,
        "why_happening": " ".join(why_parts),
        "recommended_actions": _rule_based_actions(state),
        "confidence": _confidence(state),
    }


ADVISOR_SYSTEM_PROMPT = (
    "You are a senior SRE incident advisor. Rewrite the given incident summary in clear language using ONLY its "
    "facts. Keep every number, timestamp and service name unchanged and add nothing. "
    'Return a single JSON object: {"summary": str}.'
)


# Statements of absence that a rewrite must not drop: (phrase in the source, accepted wordings)
CAVEATS = (
    ("no downstream cascade", ("no downstream cascade",)),
    ("no imminent failure", ("no imminent failure",)),
    ("not projected", ("not projected",)),
    ("no incident is indicated", ("no incident",)),
)


def rewrite_is_faithful(text: str, source: str, root_causes: List[str]) -> bool:
    """Check an LLM rewrite against the evidence-derived text it was given.

    The rewrite must keep exactly the same numbers and risk words, every named
    root cause and every statement of absence. This catches changed or dropped
    facts, not every possible false sentence added alongside them.
    """
    def numbers(s: str) -> set:
        return set(re.findall(r"\d+(?:\.\d+)?", s.replace(",", "")))

    def risk_words(s: str) -> set:
        return set(re.findall(r"\b(low|medium|high|critical)\b", s.lower()))

    low_text, low_source = text.lower(), source.lower()
    return (
        numbers(text) == numbers(source)
        and risk_words(text) == risk_words(source)
        and all(svc in text for svc in root_causes if svc in source)
        and all(any(w in low_text for w in wordings) for phrase, wordings in CAVEATS if phrase in low_source)
    )


def advisor_agent(state: IncidentState) -> IncidentState:
    t0 = time.perf_counter()
    baseline = _rule_based_report(state)
    report, generated_by = baseline, "rule_based"

    llm, provider = get_llm() if state.get("use_llm", True) else (None, "rule_based")
    if llm is not None:
        import json

        # The LLM may only reword the summary. Causes, actions and citations stay evidence-derived.
        raw = invoke_json(llm, ADVISOR_SYSTEM_PROMPT, json.dumps({"summary": baseline["summary"]}))
        text = raw.get("summary") if isinstance(raw, dict) else None
        if isinstance(text, str) and text.strip() and rewrite_is_faithful(text, baseline["summary"], state["rca_summary"]["root_cause_services"]):
            report, generated_by = {**baseline, "summary": text.strip()}, provider
        else:
            generated_by = f"rule_based (llm {provider} failed or was rejected)"

    a, r = state["anomaly_summary"], state["rca_summary"]
    evidence_msgs = [str(ev.get("event", "")) for ev in r["first_events"]]
    for anomaly in a["top_anomalies"]:
        evidence_msgs += anomaly.get("evidence_logs", [])
    prob = a["failure_probability"]
    errors = _error_logs(state["dataset"])
    root_first = errors[errors["service"].isin(r["root_cause_services"])].head(1)
    citations = [format_log_citation(row) for _, row in root_first.iterrows()]
    citations += find_log_citations(state["dataset"], evidence_msgs, limit=6)
    evaluation = load_evaluation(state["dataset"]) or {}

    full = {
        "dataset": state["dataset"],
        "display_name": state["display_name"],
        **report,
        "recommended_actions_text": [x["action"] for x in report["recommended_actions"]],
        "risk": {
            "risk_level": a["risk_level"],
            "failure_probability": prob,
            "failure_probability_pct": None if prob is None else round(prob * 100, 2),
            "time_to_failure_minutes": a["time_to_failure_minutes"],
        },
        "root_cause_services": r["root_cause_services"],
        "affected_services": r["affected_services"],
        "cascade_edges": r["cascade_edges"],
        "cascade_statement": cascade_statement(state["display_name"], r),
        "anomaly_count": a["anomaly_count"],
        "evidence_citations": list(dict.fromkeys(citations))[:6],
        "evaluation": {
            k: evaluation[k]
            for k in ("precision", "recall", "f1_score", "observable_error_window_agreement", "evaluation_note")
            if k in evaluation
        },
        "generated_by": generated_by,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    handoff = (
        f"Synthesized {len(full['recommended_actions'])} prioritized remediation action(s) via {generated_by} "
        f"(confidence {full['confidence'] * 100:.0f}%) with {len(full['evidence_citations'])} grounded log citations."
    )
    return {
        "report": full,
        "agent_trace": [{"step": 4, "agent": "advisor_agent", "elapsed_ms": _elapsed_ms(t0), "handoff_summary": handoff}],
    }


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
AGENT_SEQUENCE = (
    ("log_analyst_agent", log_analyst_agent),
    ("anomaly_prediction_agent", anomaly_prediction_agent),
    ("rca_correlator_agent", rca_correlator_agent),
    ("advisor_agent", advisor_agent),
)


def build_graph():
    """Compile the 4-node LangGraph StateGraph (``None`` if langgraph is not installed)."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return None
    graph = StateGraph(IncidentState)
    for name, fn in AGENT_SEQUENCE:
        graph.add_node(name, fn)
    graph.add_edge(START, AGENT_SEQUENCE[0][0])
    for (src, _), (dst, _) in zip(AGENT_SEQUENCE, AGENT_SEQUENCE[1:]):
        graph.add_edge(src, dst)
    graph.add_edge(AGENT_SEQUENCE[-1][0], END)
    return graph.compile()


_GRAPH = None


def _run_state(dataset: str, use_llm: bool = True) -> IncidentState:
    global _GRAPH
    ds = normalize_dataset(dataset)
    initial: IncidentState = {"dataset": ds, "display_name": display_name(ds), "use_llm": use_llm, "sources": {}, "agent_trace": []}
    if _GRAPH is None:
        _GRAPH = build_graph()
    if _GRAPH is not None:
        return _GRAPH.invoke(initial)
    # Sequential fallback with identical semantics if langgraph is unavailable
    state: Dict[str, Any] = dict(initial)
    for _, fn in AGENT_SEQUENCE:
        update = fn(state)  # type: ignore[arg-type]
        state["sources"] = {**state.get("sources", {}), **update.pop("sources", {})}
        state["agent_trace"] = state.get("agent_trace", []) + update.pop("agent_trace", [])
        state.update(update)
    return state  # type: ignore[return-value]


def run_incident_pipeline(dataset: str, save: bool = True, use_llm: bool = True) -> Dict[str, Any]:
    """Run the 4-agent pipeline for one dataset ("bgl"/"BGL"/"openstack"/"OpenStack").

    Returns the dataset's advisor report and (by default) merges it into
    ``advisor_report.json`` without touching other datasets' entries.
    """
    from p4_agents.data_sources import _CUSTOM_STORE

    state = _run_state(dataset, use_llm)
    report = {**state["report"], "sources": state.get("sources", {}), "agent_trace": state.get("agent_trace", [])}
    if state["dataset"] in _CUSTOM_STORE and use_llm:
        _CUSTOM_STORE[state["dataset"]]["report"] = report
    elif save and state["dataset"] in DATASETS:
        reports = load_advisor_reports()
        reports[state["dataset"]] = report
        write_advisor_reports({k: reports[k] for k in sorted(reports)})
    return report


def run_all(save: bool = True) -> Dict[str, Dict[str, Any]]:
    reports = {ds: run_incident_pipeline(ds, save=False) for ds in DATASETS}
    if save:
        write_advisor_reports(reports)
    return reports


if __name__ == "__main__":
    targets = sys.argv[1:]
    results = {t: run_incident_pipeline(t) for t in targets} if targets else run_all()
    for ds, rep in results.items():
        print(f"[{ds}] {rep['generated_by']} | confidence={rep['confidence']} | risk={rep['risk']['risk_level']} "
              f"| roots={rep['root_cause_services']} | actions={len(rep['recommended_actions'])}")
