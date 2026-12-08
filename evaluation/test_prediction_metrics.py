from __future__ import annotations

import pandas as pd

from evaluation.prediction_metrics import evaluate_prediction_metrics


def _metrics(counts: list[int], dataset: str = "demo") -> pd.DataFrame:
    return pd.DataFrame({
        "dataset": [dataset] * len(counts),
        "time_bucket": pd.date_range("2026-01-01", periods=len(counts), freq="5min").astype(str),
        "total_logs": [100] * len(counts),
        "error_count": counts,
        "error_rate": [value / 100 for value in counts],
        "unique_services": [1] * len(counts),
        "true_anomaly_count": [0] * len(counts),
    })


def test_backtest_never_passes_future_windows_to_predictor():
    frame = _metrics([0] * 14)
    seen_history_lengths: list[int] = []

    def predictor(history: pd.DataFrame):
        seen_history_lengths.append(len(history))
        return {"demo": {"risk_level": "LOW"}}

    evaluate_prediction_metrics(frame, predictor=predictor)
    assert seen_history_lengths == [1, 2]


def test_backtest_labels_a_future_threshold_breach():
    frame = _metrics([0, 0, 0, 55] + [0] * 10)

    def predictor(_: pd.DataFrame):
        return {"demo": {"risk_level": "HIGH"}}

    result = evaluate_prediction_metrics(frame, predictor=predictor)["demo"]
    assert result["actual_failure_windows"] > 0
    assert result["tp"] > 0
    assert result["windows_evaluated"] == 2


def test_backtest_skips_windows_already_at_failure_threshold():
    frame = _metrics([0, 55, 0] + [0] * 11)
    result = evaluate_prediction_metrics(frame, predictor=lambda _: {"demo": {"risk_level": "LOW"}})["demo"]
    assert result["skipped_current_failure_windows"] == 1
    assert result["windows_evaluated"] == 1


def test_backtest_marks_no_positive_dataset_not_applicable():
    frame = _metrics([0] * 15)
    result = evaluate_prediction_metrics(frame, predictor=lambda _: {"demo": {"risk_level": "LOW"}})["demo"]
    assert result["status"] == "not_applicable"
    assert result["precision"] is None
    assert result["recall"] is None
    assert result["f1_score"] is None


def test_backtest_reports_confusion_metrics():
    frame = _metrics([0, 55, 0] + [0] * 13)
    calls = 0

    def predictor(_: pd.DataFrame):
        nonlocal calls
        calls += 1
        return {"demo": {"risk_level": "HIGH" if calls < 3 else "LOW"}}

    result = evaluate_prediction_metrics(frame, predictor=predictor)["demo"]
    assert (result["tp"], result["fp"], result["tn"], result["fn"]) == (1, 1, 1, 0)
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0
    assert result["f1_score"] == 0.6667
    assert result["false_positive_rate"] == 0.5
