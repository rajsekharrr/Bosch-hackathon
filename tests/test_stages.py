"""Unit tests for each pipeline stage (P1 ingest, P2 detect + predict, P3 RCA, P4 agents)."""

from __future__ import annotations

import pandas as pd
import pytest

from conftest import ROOT_SERVICE, VICTIM_SERVICE
from shared.schemas import METRICS_COLUMNS, UNIFIED_LOG_COLUMNS

RISK_LEVELS = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}


# --------------------------------------------------------------------------- P1
def test_ingest_parses_every_line_into_unified_schema(incident_log, incident_frames):
    logs, metrics = incident_frames
    n_lines = sum(1 for line in incident_log.read_text().splitlines() if line.strip())
    assert len(logs) == n_lines
    assert list(logs.columns) == UNIFIED_LOG_COLUMNS
    assert list(metrics.columns) == METRICS_COLUMNS
    assert set(logs["level"]) == {"INFO", "ERROR"}
    assert {ROOT_SERVICE, VICTIM_SERVICE} <= set(logs["service"])
    assert (logs["is_error"] == (logs["level"] == "ERROR").astype(int)).all()


def test_ingest_buckets_into_five_minute_windows(incident_frames):
    logs, metrics = incident_frames
    assert len(metrics) == 30  # 150 minutes / 5
    assert metrics["total_logs"].sum() == len(logs)
    assert metrics["error_count"].sum() == logs["is_error"].sum()
    assert metrics["error_rate"].between(0, 1).all()
    gaps = pd.to_datetime(metrics["time_bucket"]).diff().dropna().unique()
    assert list(gaps) == [pd.Timedelta(minutes=5)]


def test_ingest_accepts_csv_and_bgl_formats():
    from p1_data.ingest import process_uploaded_log

    csv = b"timestamp,service,level,message\n2026-03-01 10:00:00,api,INFO,ok\n2026-03-01 10:00:05,db,ERROR,timeout\n"
    logs, _ = process_uploaded_log(csv, "metrics.csv", dataset_name="csv_case")
    assert len(logs) == 2 and logs["is_error"].tolist() == [0, 1]

    bgl = (b"- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO "
           b"instruction cache parity error corrected\n"
           b"APPREAD 1117869872 2005.06.04 R04-M1-N4-I:J18-U11 2005-06-04-00.24.32.398284 R04-M1-N4-I:J18-U11 RAS APP FATAL "
           b"ciod: failed to read message prefix on control stream\n")
    logs, _ = process_uploaded_log(bgl, "bgl_sample.log", dataset_name="bgl_case")
    assert len(logs) == 2
    assert logs["is_error"].sum() == 1


def test_ingest_empty_file_returns_empty_frames():
    from p1_data.ingest import process_uploaded_log

    logs, metrics = process_uploaded_log(b"\n\n", "empty.log")
    assert logs.empty and metrics.empty


# --------------------------------------------------------------------------- P2
def test_detector_flags_the_failure_windows_with_evidence(incident_frames):
    from p2_anomaly.detector import STATUS_CONFIRMED, detect_anomalies_from_frames

    logs, metrics = incident_frames
    records, _ = detect_anomalies_from_frames(metrics, logs)
    confirmed = [r for r in records if r["status"] == STATUS_CONFIRMED]
    assert confirmed, "the incident windows should be confirmed anomalies"
    first = min(pd.Timestamp(r["time_bucket"]) for r in confirmed)
    assert first >= pd.Timestamp("2026-03-01 12:00:00"), "no anomaly may be raised before the incident starts"
    for r in confirmed:
        assert 0 <= r["severity_score"] <= 100
        assert ROOT_SERVICE in r["affected_services"] or VICTIM_SERVICE in r["affected_services"]
        assert r["evidence_logs"], "each anomaly carries log evidence"
    severities = [r["severity_score"] for r in sorted(confirmed, key=lambda r: r["time_bucket"])]
    assert severities == sorted(severities), "severity grows as the incident escalates"


def test_detector_suppresses_a_harmless_traffic_spike(quiet_frames):
    from p2_anomaly.detector import STATUS_CONFIRMED, STATUS_SUPPRESSED, detect_anomalies_from_frames

    logs, metrics = quiet_frames
    records, _ = detect_anomalies_from_frames(metrics, logs)
    assert not [r for r in records if r["status"] == STATUS_CONFIRMED]
    assert [r for r in records if r["status"] == STATUS_SUPPRESSED], "the volume burst is reported as a normal spike"


def test_evaluation_aligns_equivalent_five_minute_timestamp_formats():
    """Evaluation compares canonical five-minute windows, not timestamp strings."""
    from p2_anomaly.detector import STATUS_CONFIRMED, evaluate_detection_metrics

    metrics = pd.DataFrame([
        {
            "dataset": "alignment_case", "time_bucket": "2026-03-01T12:00:00.000Z",
            "total_logs": 100, "error_count": 8, "error_rate": 0.08,
            "unique_services": 2, "true_anomaly_count": 4,
        },
    ])
    records = [{
        "dataset": "alignment_case", "time_bucket": "2026-03-01 12:04:59",
        "status": STATUS_CONFIRMED,
    }]

    evaluation = evaluate_detection_metrics(metrics, records, output_path=None)["alignment_case"]
    assert evaluation["tp"] == 1
    assert evaluation["recall"] == 1.0
    assert evaluation["observable_error_window_agreement"]["tp"] == 1


# --------------------------------------------------------------------------- P2 predictor
def test_predictor_sees_rising_risk_and_projects_failure(incident_frames):
    from p2_anomaly.predictor import predict_failure_from_metrics

    _, metrics = incident_frames
    pred = predict_failure_from_metrics(metrics)["incident_demo"]
    assert pred["risk_level"] in {"HIGH", "CRITICAL"}
    assert 0.5 <= pred["failure_probability"] <= 1.0
    assert pred["trend_slope"] > 0
    assert pred["time_to_failure_minutes"] is not None
    assert pred["drivers"]


def test_predictor_stays_low_on_quiet_logs(quiet_frames):
    from p2_anomaly.predictor import predict_failure_from_metrics

    _, metrics = quiet_frames
    pred = predict_failure_from_metrics(metrics)["quiet_demo"]
    assert pred["risk_level"] == "LOW"
    assert pred["failure_probability"] < 0.1
    assert pred["time_to_failure_minutes"] is None


# --------------------------------------------------------------------------- P3
def test_rca_names_the_root_cause_and_its_victim(incident_frames):
    from p3_graph.correlator import build_rca_graph_from_df

    logs, _ = incident_frames
    graph = build_rca_graph_from_df(logs)["incident_demo"]
    assert graph["root_cause_services"] == [ROOT_SERVICE]
    roles = {n["id"]: n.get("role") for n in graph["nodes"]}
    assert roles[ROOT_SERVICE] == "root_cause"
    assert VICTIM_SERVICE in roles and roles[VICTIM_SERVICE] != "root_cause"
    edge = next(e for e in graph["edges"] if e["source"] == ROOT_SERVICE and e["target"] == VICTIM_SERVICE)
    assert 0 < edge["avg_lag_sec"] < 60
    assert edge["evidence_snippet"]
    assert graph["timeline_events"][0]["service"] == ROOT_SERVICE


def test_rca_is_empty_without_errors(quiet_frames):
    from p3_graph.correlator import build_rca_graph_from_df

    logs, _ = quiet_frames
    graph = build_rca_graph_from_df(logs)["quiet_demo"]
    assert graph["nodes"] == [] and graph["root_cause_services"] == []


def test_rca_prefers_current_error_evidence_over_stale_labelled_info():
    """Ground-truth labels must not turn an old routine INFO event into RCA evidence."""
    from p3_graph.correlator import build_rca_graph_from_df

    logs = pd.DataFrame([
        {
            "log_id": "old-info", "dataset": "stale_info_case", "timestamp": "2026-03-01 09:00:00",
            "service": "lifecycle.service", "level": "INFO", "is_error": 0, "label": 1,
            "raw_message": "Routine instance lifecycle completed successfully",
        },
        {
            "log_id": "root-error", "dataset": "stale_info_case", "timestamp": "2026-03-01 12:00:00",
            "service": "database.service", "level": "ERROR", "is_error": 1, "label": 0,
            "raw_message": "Database connection pool exhausted",
        },
        {
            "log_id": "victim-error", "dataset": "stale_info_case", "timestamp": "2026-03-01 12:00:20",
            "service": "api.service", "level": "ERROR", "is_error": 1, "label": 0,
            "raw_message": "Request failed because database is unavailable",
        },
    ])

    graph = build_rca_graph_from_df(logs)["stale_info_case"]
    assert graph["root_cause_services"] == ["database.service"]
    assert {node["id"] for node in graph["nodes"]} == {"database.service", "api.service"}
    assert graph["timeline_events"][0]["service"] == "database.service"


# --------------------------------------------------------------------------- P4
@pytest.fixture(scope="module")
def registered_incident(incident_frames):
    from p2_anomaly.detector import detect_anomalies_from_frames
    from p2_anomaly.predictor import predict_failure_from_metrics
    from p3_graph.correlator import build_rca_graph_from_df
    from p4_agents import register_custom_dataset

    logs, metrics = incident_frames
    anomalies, _ = detect_anomalies_from_frames(metrics, logs)
    return register_custom_dataset(
        "incident_demo", logs_df=logs, metrics_df=metrics, anomalies=anomalies,
        prediction=predict_failure_from_metrics(metrics)["incident_demo"],
        rca=build_rca_graph_from_df(logs)["incident_demo"],
    )


def test_agents_produce_why_and_what_next_without_an_llm(registered_incident):
    from p4_agents import run_incident_pipeline
    from p4_agents.workflow import AGENT_SEQUENCE

    report = run_incident_pipeline(registered_incident, save=False)
    assert 3 <= len(AGENT_SEQUENCE) <= 5, "the brief asks for 3-5 agents"
    assert report["summary"].strip() and report["why_happening"].strip()
    assert ROOT_SERVICE in report["why_happening"]
    assert 0 <= report["confidence"] <= 1
    assert 1 <= len(report["recommended_actions"]) <= 5
    for action in report["recommended_actions"]:
        assert {"action", "priority", "confidence", "expected_recovery"} <= set(action)
    assert [t["agent"] for t in report["agent_trace"]] == [name for name, _ in AGENT_SEQUENCE]


def test_ask_logs_answers_root_cause_question(registered_incident):
    from p4_agents import ask_logs

    answer = ask_logs("Which service is the root cause?", registered_incident)
    text = answer["answer"] if isinstance(answer, dict) else str(answer)
    assert ROOT_SERVICE in text
