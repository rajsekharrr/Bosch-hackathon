"""Smoke tests for the P4 agents. Run: python p4_agents/test_pipeline.py  (or: pytest p4_agents/test_pipeline.py)

Forces the deterministic rule-based path (LOGPULSE_DISABLE_LLM=1) so results do
not depend on API keys or network, and checks:
  * both datasets produce a valid advisor_report.json entry (lowercase keys),
  * the CSV fallbacks work when upstream P2/P3 JSONs are missing,
  * ask_logs() returns grounded answers with unified_logs.csv citations.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["LOGPULSE_DISABLE_LLM"] = "1"

from shared.schemas import ADVISOR_REPORT_PATH, AdvisorReport  # noqa: E402

from p4_agents import ask_logs, run_incident_pipeline  # noqa: E402
from p4_agents import data_sources  # noqa: E402
from p4_agents.workflow import AGENT_SEQUENCE, run_all  # noqa: E402

ALLOWED_PRIORITIES = {"HIGH", "MEDIUM", "LOW"}


def _check_report(ds: str, report: dict) -> None:
    for key in ("summary", "why_happening", "recommended_actions", "confidence"):
        assert key in report, f"{ds}: missing {key}"
    assert report["summary"].strip() and report["why_happening"].strip()
    assert 0.0 <= report["confidence"] <= 1.0
    assert 1 <= len(report["recommended_actions"]) <= 5
    for action in report["recommended_actions"]:
        assert set(action) == {"action", "priority", "confidence", "expected_recovery"}, action
        assert action["priority"] in ALLOWED_PRIORITIES
        assert isinstance(action["confidence"], int) and 0 <= action["confidence"] <= 100
    # Shared-schema compatible view (recommended_actions as List[str])
    AdvisorReport(**{**report, "recommended_actions": report["recommended_actions_text"]})
    trace = report["agent_trace"]
    assert [t["agent"] for t in trace] == [name for name, _ in AGENT_SEQUENCE]
    for idx, entry in enumerate(trace, start=1):
        assert entry["step"] == idx
        assert isinstance(entry["elapsed_ms"], int) and entry["elapsed_ms"] >= 1
        assert isinstance(entry["handoff_summary"], str) and entry["handoff_summary"].strip()
    assert any(c.startswith("log_") for c in report["evidence_citations"]), f"{ds}: no log citations"


def test_pipeline_both_datasets() -> None:
    run_all()
    path = data_sources.resolve(ADVISOR_REPORT_PATH)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert set(saved) == {"bgl", "openstack"}, saved.keys()
    for ds, report in saved.items():
        _check_report(ds, report)
        assert not any(v.startswith("fallback") for v in report["sources"].values()), report["sources"]


def test_dataset_name_normalization() -> None:
    for alias, ds in (("OpenStack", "openstack"), ("BGL", "bgl")):
        report = run_incident_pipeline(alias, save=False)
        assert report["dataset"] == ds


def test_fallbacks_when_upstream_json_missing() -> None:
    real_read = data_sources._read_json
    missing = {data_sources.ANOMALIES_PATH, data_sources.PREDICTIONS_PATH, data_sources.RCA_GRAPH_PATH}
    with mock.patch.object(data_sources, "_read_json", lambda p: None if p in missing else real_read(p)):
        for ds in ("bgl", "openstack"):
            report = run_incident_pipeline(ds, save=False)
            _check_report(ds, report)
            assert all(report["sources"][k].startswith("fallback") for k in ("anomalies", "predictions", "rca_graph"))


def test_ask_logs_grounded() -> None:
    questions = {
        "What's wrong with my logs?": None,
        "Which service failed first?": "root_cause",
        "What should I do next?": "actions",
        "What is the failure risk?": "risk",
        "When was the worst anomaly spike?": "anomalies",
    }
    for ds in ("openstack", "BGL"):
        for question, intent in questions.items():
            result = ask_logs(question, ds)
            assert set(result) >= {"answer", "citations"}
            assert result["answer"].strip(), question
            assert any(c.startswith("log_") for c in result["citations"]), f"{ds}/{question}: no log citations"
            if intent:
                assert intent in result["intents"], (question, result["intents"])
    first = ask_logs("Which service failed first?", "bgl")
    assert "RAS.APP" in first["answer"]

OPENSTACK_ROOT = "oslo_service.periodic_task"
NO_CASCADE = "No downstream cascade was established"


def test_openstack_root_cause_and_no_invented_cascade() -> None:
    report = run_incident_pipeline("openstack", save=False)
    assert report["root_cause_services"] == [OPENSTACK_ROOT]
    assert report["cascade_edges"] == [] and report["affected_services"] == []
    assert NO_CASCADE in report["why_happening"] and " -> " not in report["why_happening"]
    text = json.dumps([report["why_happening"], report["recommended_actions"], report["evidence_citations"]])
    assert "nova.compute.claims" not in text and "2017-05-14" not in text
    assert all("[Evidence:" in a["action"] for a in report["recommended_actions"])
    assert all(a["expected_recovery"].startswith("Time not estimated") for a in report["recommended_actions"])


def test_judge_questions_openstack() -> None:
    def ask(question: str) -> str:
        result = ask_logs(question, "OpenStack")
        assert result["citations"], question
        assert not any("2017-05-14" in c for c in result["citations"]), (question, result["citations"])
        return result["answer"]

    assert OPENSTACK_ROOT in ask("What is happening?")
    assert OPENSTACK_ROOT in ask("Which service is the root cause?")
    assert OPENSTACK_ROOT in ask("What evidence supports this?")
    assert "LOW" in ask("What is the predicted risk?")
    assert "not projected" in ask("When could it fail?")
    actions = ask("What should I do next?")
    assert "Recommended next steps" in actions and "[Evidence:" in actions
    assert NO_CASCADE in ask("Which services were affected?")


def test_qa_ignores_stale_saved_report() -> None:
    stale = {"openstack": {"summary": "stale", "root_cause_services": ["nova.compute.claims"]}}
    with mock.patch.object(data_sources, "load_advisor_reports", lambda: stale):
        answer = ask_logs("Which service is the root cause?", "openstack")["answer"]
    assert OPENSTACK_ROOT in answer and "nova.compute.claims" not in answer


def test_llm_cannot_introduce_new_facts() -> None:
    from p4_agents import workflow

    invented = {"summary": "42 hosts crashed.", "recommended_actions": [{"action": "delete the database"}]}
    with mock.patch.object(workflow, "get_llm", lambda: (object(), "fake")), \
            mock.patch.object(workflow, "invoke_json", lambda *args: invented):
        report = run_incident_pipeline("openstack", save=False)
    assert "42 hosts" not in report["summary"]
    assert "delete the database" not in json.dumps(report["recommended_actions"])


def test_llm_rewrite_cannot_change_or_drop_facts() -> None:
    from p4_agents import workflow

    base = run_incident_pipeline("bgl", save=False, use_llm=False)["summary"]

    def rewritten(text: str) -> dict:
        with mock.patch.object(workflow, "get_llm", lambda: (object(), "fake")), \
                mock.patch.object(workflow, "invoke_json", lambda *args: {"summary": text}):
            return run_incident_pipeline("bgl", save=False)

    for bad in (
        "The database was deleted and everything is healthy.",
        base.replace("MEDIUM", "CRITICAL"),
        base.replace("no imminent failure projected", "failure is imminent"),
    ):
        assert rewritten(bad)["summary"] == base, bad
    faithful = "Overview. " + base
    assert rewritten(faithful)["summary"] == faithful


def test_plain_language_questions() -> None:
    assert ask_logs("How do you know?", "bgl")["intents"] == ["evidence"]
    assert ask_logs("Is it going to crash soon?", "bgl")["intents"] == ["risk"]


def test_dashboard_quick_questions() -> None:
    assert ask_logs("How much time until failure?", "bgl")["intents"] == ["risk"]
    assert ask_logs("Which service is the root cause?", "bgl")["intents"] == ["root_cause"]
    assert ask_logs("What's with your logs?", "bgl")["intents"] == ["overview"]


def test_dashboard_action_confidence_is_a_fraction() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "p5_ui"))
    import core

    report = run_incident_pipeline("bgl", save=False)
    shown = [a["confidence"] for a in core.normalize_actions(report)]
    assert shown == [a["confidence"] / 100 for a in report["recommended_actions"]]
    assert core.normalize_actions({"recommended_actions": [{"action": "x", "confidence": 0.7}]})[0]["confidence"] == 0.7


def test_grounding_checks_pass_and_catch_a_fake_citation() -> None:
    from p4_agents.validate import grounding_checks

    for ds in ("bgl", "openstack"):
        report = run_incident_pipeline(ds, save=False)
        logs, rca = data_sources.logs_for(ds), data_sources.load_rca(ds)[0]
        assert all(c["passed"] for c in grounding_checks(report, logs, rca)), ds
    fake = {**report, "recommended_actions": [
        {"action": "Restart. [Evidence: log_999999 at 2017-05-16 03:19:45, nova.api]"}]}
    assert grounding_checks(fake, logs, rca)[0]["passed"] is False


def _register_synthetic_incident() -> str:
    """Same planted cascade as tests/conftest.py (read-only reuse)."""
    import importlib.util

    from p1_data.ingest import process_uploaded_log
    from p2_anomaly.detector import detect_anomalies_from_frames
    from p2_anomaly.predictor import predict_failure_from_metrics
    from p3_graph.correlator import build_rca_graph_from_df
    from p4_agents import register_custom_dataset

    path = Path(__file__).resolve().parent.parent / "tests" / "conftest.py"
    spec = importlib.util.spec_from_file_location("p4_incident_fixture", path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    raw = ("\n".join(fixture.build_lines()) + "\n").encode("utf-8")
    logs, metrics = process_uploaded_log(raw, "incident_demo.log", dataset_name="p4_incident")
    anomalies, _ = detect_anomalies_from_frames(metrics, logs)
    return register_custom_dataset(
        "p4_incident", logs_df=logs, metrics_df=metrics, anomalies=anomalies,
        prediction=predict_failure_from_metrics(metrics)["p4_incident"],
        rca=build_rca_graph_from_df(logs)["p4_incident"],
    )


def test_synthetic_incident_explains_cascade() -> None:
    key = _register_synthetic_incident()
    try:
        result = ask_logs("Which services were affected?", key)
        assert "nova.compute.claims -> nova.compute.manager" in result["answer"], result["answer"]
        assert result["citations"]
    finally:
        data_sources._CUSTOM_STORE.pop(key, None)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    # Re-write the canonical report last so the fallback test never leaves stale output
    run_all()
    for ds in ("openstack", "bgl"):
        for q in ("Which service failed first?", "What should I do next?"):
            r = ask_logs(q, ds)
            print(f"\n[{ds}] Q: {q}\n{r['answer']}\nCitations: {r['citations'][:4]}")
    print(f"\nAll {len(tests)} tests passed.")
