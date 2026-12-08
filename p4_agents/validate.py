"""Evidence checks for the advisor report.

They confirm that the advice is backed by the logs and the RCA graph. They do
not show that an action will fix the fault.

Run:  python p4_agents/validate.py     (BGL, OpenStack and the sample incident)
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ACTION_REF = re.compile(r"\[Evidence: (log_\S+) at (\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d), ([^\]]+)\]")


def _check(label: str, good: int, total: int) -> Dict[str, Any]:
    """``passed`` is None when there was nothing to check, so an empty case never reads as a pass."""
    return {"label": label, "passed": None if total == 0 else good == total, "detail": f"{good} of {total}"}


def grounding_checks(report: Dict[str, Any], logs: pd.DataFrame, rca: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Compare an advisor report with the log rows and RCA graph it claims to be based on."""
    rows = {str(r["log_id"]): r for r in logs.to_dict("records")}

    def matches(log_id: str, timestamp: str, service: str, error_only: bool) -> bool:
        row = rows.get(log_id)
        return (
            row is not None
            and str(row["timestamp"])[:19] == timestamp[:19]
            and str(row["service"]) == service
            and (not error_only or int(row["is_error"]) == 1)
        )

    refs = [ref for a in report.get("recommended_actions", []) if isinstance(a, dict)
            for ref in ACTION_REF.findall(str(a.get("action", "")))]
    cites = [str(c).split(" | ") for c in report.get("evidence_citations", [])]
    roots = list(report.get("root_cause_services", []))
    graph_roots = list(rca.get("root_cause_services", []))
    graph_edges = {(e.get("source"), e.get("target")) for e in rca.get("edges", [])}
    claimed = [(e.get("source"), e.get("target")) for e in report.get("cascade_edges", [])]

    checks = [
        _check("Log lines cited in actions are real errors",
               sum(matches(*ref, error_only=True) for ref in refs), len(refs)),
        _check("Evidence citations are found in the logs",
               sum(len(c) >= 4 and matches(c[0], c[1], c[2], error_only=False) for c in cites), len(cites)),
        {"label": "Root cause matches the graph", "passed": roots == graph_roots,
         "detail": ", ".join(roots) or "none"},
    ]
    if claimed:
        checks.append(_check("Cascade links exist in the graph", sum(e in graph_edges for e in claimed), len(claimed)))
    else:
        checks.append({"label": "No cascade claimed without a link", "passed": " -> " not in str(report.get("why_happening", "")),
                       "detail": "no links"})
    return checks


def _register_sample() -> str:
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "p5_ui"))
    import core
    from p1_data.ingest import process_uploaded_log
    from p2_anomaly.detector import detect_anomalies_from_frames
    from p2_anomaly.predictor import predict_failure_from_metrics
    from p3_graph.correlator import build_rca_graph_from_df
    from p4_agents import register_custom_dataset

    logs, metrics = process_uploaded_log(core.sample_incident_log_bytes(), "sample_incident.log", dataset_name="sample")
    anomalies, _ = detect_anomalies_from_frames(metrics, logs)
    return register_custom_dataset(
        "sample", logs_df=logs, metrics_df=metrics, anomalies=anomalies,
        prediction=predict_failure_from_metrics(metrics)["sample"],
        rca=build_rca_graph_from_df(logs)["sample"], display="Sample incident",
    )


def main() -> int:
    os.environ["LOGPULSE_DISABLE_LLM"] = "1"
    logging.disable(logging.WARNING)  # Streamlit warns when imported outside its server
    from p4_agents.data_sources import display_name, load_rca, logs_for
    from p4_agents.workflow import run_incident_pipeline

    failed = 0
    for dataset in ("bgl", "openstack", _register_sample()):
        report = run_incident_pipeline(dataset, save=False, use_llm=False)
        again = run_incident_pipeline(dataset, save=False, use_llm=False)
        checks = grounding_checks(report, logs_for(dataset), load_rca(dataset)[0])
        same = all(report[k] == again[k] for k in ("summary", "why_happening", "recommended_actions"))
        checks.append({"label": "Same advice on a rerun", "passed": same, "detail": "yes" if same else "no"})
        print(f"\n{display_name(dataset)}")
        for c in checks:
            status = {True: "PASS", False: "FAIL", None: "N/A "}[c["passed"]]
            failed += c["passed"] is False
            print(f"  {status}  {c['label']} ({c['detail']})")
    print(f"\n{'All checks passed' if not failed else f'{failed} check(s) failed'}.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
