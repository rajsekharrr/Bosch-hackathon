"""P4: Natural-language log Q&A (Stretch Goal #3).

``ask_logs(question, dataset)`` answers questions such as "What's wrong with
my logs?", "Which service failed first?" or "What should I do next?" using
only the processed logs, P2 anomalies/predictions, P3 RCA graph and the P4
advisor report. Every answer carries citations: artifact references plus
``log_id | timestamp | service | level | message`` lines from unified_logs.csv.

With GEMINI_API_KEY / GROQ_API_KEY the grounded facts are phrased by the LLM;
otherwise (or on any LLM failure) a deterministic template answer is returned.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from p4_agents.data_sources import (  # noqa: E402
    display_name,
    find_log_citations,
    format_log_citation,
    load_anomalies,
    logs_for,
    normalize_dataset,
)
from p4_agents.llm import get_llm, invoke_json  # noqa: E402
from p4_agents.workflow import numbers_are_grounded, run_incident_pipeline  # noqa: E402

INTENT_PATTERNS: List[Tuple[str, str]] = [
    ("overview", r"\b(happening|wrong|going on|overview|summar|status)"),
    ("root_cause", r"\b(first|root|cause|origin|start|began|why|culprit)"),
    ("evidence", r"\b(evidence|proof|prove|support|show me|citation)"),
    ("risk", r"\b(risk|predict|forecast|probab|future|ttf\b|time.to.failure)|\b(will|could|when|soon)\b.*\bfail"),
    ("affected", r"\b(affect|impact|downstream|cascade|propagat|victim|spread)"),
    ("anomalies", r"\b(anomal|spike|peak|worst|severity|outlier)"),
    ("actions", r"\b(do\b.*\bnext|should|next step|fix|recommend|action|resolv|mitigat|remediat)"),
    ("services", r"\b(noisy|noisiest|most errors)"),
    ("accuracy", r"\b(accura|precision|recall|f1\b|metric)"),
]


def _detect_intents(question: str) -> List[str]:
    q = question.lower()
    intents = [name for name, pat in INTENT_PATTERNS if re.search(pat, q)]
    return intents or ["overview"]


def _get_report(ds: str) -> Dict[str, Any]:
    """Rebuild from the current artifacts so answers never come from a stale saved report."""
    return run_incident_pipeline(ds, save=False, use_llm=False)


def _error_rows(ds: str):
    logs = logs_for(ds)
    return logs[logs["is_error"] == 1].sort_values("timestamp", kind="stable")


def _first_error_citations(ds: str, services: List[str], limit: int = 3) -> List[str]:
    errors = _error_rows(ds)
    if services:
        errors = errors[errors["service"].isin(services)]
    return [format_log_citation(row) for _, row in errors.drop_duplicates("raw_message").head(limit).iterrows()]


def _facts(ds: str, intents: List[str], report: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (fact sentences, citations) for the detected intents."""
    name = display_name(ds)
    risk = report.get("risk", {})
    roots = report.get("root_cause_services") or []
    affected = report.get("affected_services") or []
    facts: List[str] = []
    cites: List[str] = []

    if "overview" in intents:
        facts.append(report["summary"])
        if roots:
            facts.append(f"Root-cause service: {', '.join(roots)}. {report['cascade_statement']}")
        cites += [f"advisor_report.json#{ds}.summary", f"predictions.json#{ds}"]

    if "root_cause" in intents:
        if roots:
            first = _first_error_citations(ds, roots, limit=1)
            text = f"The evidence-backed root-cause service for {name} is {', '.join(roots)}."
            if first:
                _, timestamp, _, level, message = first[0].split(" | ", 4)
                text += f" Its first error: {timestamp} ({level}) {message}."
            facts.append(f"{text} {report['cascade_statement']}")
        else:
            facts.append(f"No root-cause service was identified for {name}.")
        cites.append(f"rca_graph.json#{ds}.root_cause_services")
        cites += _first_error_citations(ds, roots)

    if "evidence" in intents:
        lines = _first_error_citations(ds, roots)
        if lines:
            facts.append(f"Evidence from {', '.join(roots) or name}:\n" + "\n".join(f"- {c}" for c in lines))
        else:
            facts.append(f"There are no error-level log lines for {name}, so there is no failure evidence.")
        cites += [f"anomalies.json#{ds}", f"rca_graph.json#{ds}"] + lines

    if "risk" in intents:
        pct = risk.get("failure_probability_pct")
        ttf = risk.get("time_to_failure_minutes")
        facts.append(
            f"Predicted risk for {name} is {risk.get('risk_level', 'UNKNOWN')} "
            f"({'n/a' if pct is None else f'{pct:.2f}%'} failure probability). "
            + ("Time to failure is not projected because the error trend is stable or recovering."
               if ttf is None else f"Estimated time to failure is ~{ttf:.0f} minutes (a trend estimate, not a deadline).")
        )
        cites.append(f"predictions.json#{ds}")

    if "affected" in intents:
        edges = report.get("cascade_edges") or []
        cites.append(f"rca_graph.json#{ds}.edges")
        if edges:
            facts.append(f"Affected downstream of {', '.join(roots)}: {', '.join(affected)}. {report['cascade_statement']}")
            cites += [str(e["evidence_snippet"]) for e in edges[:2] if e.get("evidence_snippet")]
            cites += _first_error_citations(ds, affected, limit=2)
        else:
            facts.append(report["cascade_statement"])
        cites += _first_error_citations(ds, roots, limit=1)

    if "anomalies" in intents:
        all_anomalies, src = load_anomalies(ds)
        anomalies = [a for a in all_anomalies if str(a.get("status", "Confirmed Anomaly")) != "Normal Traffic Spike (Suppressed)"]
        top = sorted(anomalies, key=lambda a: a.get("severity_score", 0), reverse=True)[:3]
        if top:
            listing = "; ".join(
                f"{a['time_bucket']} (severity {a['severity_score']:.1f}, {', '.join(a.get('affected_services', [])) or 'n/a'})"
                for a in top
            )
            facts.append(f"{len(anomalies)} anomalies detected in {name}. Most severe: {listing}.")
            cites += [f"{src}#{a['anomaly_id']}" for a in top]
            cites += find_log_citations(ds, [m for a in top for m in a.get("evidence_logs", [])[:1]], limit=3)
        else:
            facts.append(f"No anomalies were detected for {name}.")

    if "services" in intents:
        counts = _error_rows(ds)["service"].value_counts().head(5)
        if len(counts):
            facts.append(
                f"Services with the most ERROR/FATAL logs in {name}: "
                + ", ".join(f"{svc} ({n})" for svc, n in counts.items()) + "."
            )
            cites.append(f"unified_logs.csv#{ds}.is_error")

    if "actions" in intents:
        lines = [
            f"{i}. [{a['priority']}] {a['action']}"
            for i, a in enumerate(report.get("recommended_actions", []), start=1)
        ]
        facts.append(f"Recommended next steps for {name}:\n" + "\n".join(lines))
        cites.append(f"advisor_report.json#{ds}.recommended_actions")

    if "accuracy" in intents:
        ev = report.get("evaluation") or {}
        if "f1_score" in ev:
            text = (f"Detection against supplied labels for {name}: precision {ev['precision']}, "
                    f"recall {ev['recall']}, F1 {ev['f1_score']}.")
            seen = ev.get("observable_error_window_agreement")
            if seen:
                text += f" Agreement with windows that contain real errors (a separate measure): F1 {seen['f1_score']}."
            facts.append(f"{text} {ev.get('evaluation_note', '')}".strip())
            cites.append(f"evaluation_metrics.json#{ds}")
        else:
            facts.append(f"No evaluation metrics are available for {name}.")

    # Ground substantive answers in raw log lines
    if not any(c.startswith("log") for c in cites):
        cites += report.get("evidence_citations", [])[:3]
    return facts, list(dict.fromkeys(cites))


CHAT_SYSTEM_PROMPT = (
    "You are LogPulse, an SRE assistant. Answer the user's question about their logs using ONLY the provided facts. "
    "Be concise (<=150 words), keep numbers, service names and timestamps exactly as given, and do not add new facts. "
    'Return JSON: {"answer": str}.'
)


def ask_logs(question: str, dataset: str = "openstack") -> Dict[str, Any]:
    """Answer a natural-language question about ``dataset`` ("bgl" / "openstack", any casing)."""
    ds = normalize_dataset(dataset)
    report = _get_report(ds)
    intents = _detect_intents(question or "")
    facts, citations = _facts(ds, intents, report)
    answer = "\n\n".join(facts)

    llm, provider = get_llm()
    generated_by = "rule_based"
    if llm is not None:
        raw = invoke_json(llm, CHAT_SYSTEM_PROMPT, json.dumps({"question": question, "facts": facts}))
        text = raw.get("answer") if isinstance(raw, dict) else None
        # Reject rewrites that add numbers, drop the root cause, or lose the "no cascade" caveat.
        named = [svc for svc in report.get("root_cause_services", []) if svc in answer]
        if (
            isinstance(text, str) and text.strip()
            and numbers_are_grounded(text, answer)
            and all(svc in text for svc in named)
            and ("No downstream cascade" not in answer or "no downstream cascade" in text.lower())
        ):
            answer, generated_by = text.strip(), provider

    return {
        "answer": answer,
        "citations": citations,
        "dataset": ds,
        "intents": intents,
        "generated_by": generated_by,
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "What's wrong with my logs?"
    ds_arg = sys.argv[1] if len(sys.argv) > 1 else "openstack"
    result = ask_logs(q, ds_arg)
    print(result["answer"])
    print("\nCitations:")
    for c in result["citations"]:
        print(" -", c)
