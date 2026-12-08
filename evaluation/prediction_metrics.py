"""Causal backtest metrics for the LogPulse failure-risk predictor.

For each five-minute window, the predictor sees that window and its history
only.  A positive outcome means a critical error threshold is crossed during
the following hour (12 windows), not that the current window is already in
failure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p2_anomaly.predictor import (  # noqa: E402
    BUCKET_MINUTES,
    CRITICAL_ERROR_COUNT,
    CRITICAL_ERROR_RATE,
    predict_failure_from_metrics,
)
from shared.schemas import METRICS_PATH  # noqa: E402

OUTPUT_PATH = "data/processed/prediction_metrics.json"
FORECAST_HORIZON_WINDOWS = 12
PREDICTION_DEFINITION = (
    "HIGH or CRITICAL risk level from the causal predictor using only data "
    "available up to the current five-minute window."
)
FAILURE_DEFINITION = (
    "Any of the next 12 five-minute windows reaches an error rate of at least "
    "10% or an error count of at least 50."
)

Predictor = Callable[[pd.DataFrame], Dict[str, Dict]]


def _is_failure(window: pd.DataFrame) -> bool:
    return bool(
        ((window["error_rate"].astype(float) >= CRITICAL_ERROR_RATE)
         | (window["error_count"].astype(float) >= CRITICAL_ERROR_COUNT)).any()
    )


def _metric_summary(y_true: List[int], y_pred: List[int]) -> Dict[str, Optional[float] | int]:
    tp = sum(1 for actual, predicted in zip(y_true, y_pred) if actual and predicted)
    fp = sum(1 for actual, predicted in zip(y_true, y_pred) if not actual and predicted)
    tn = sum(1 for actual, predicted in zip(y_true, y_pred) if not actual and not predicted)
    fn = sum(1 for actual, predicted in zip(y_true, y_pred) if actual and not predicted)
    positives = tp + fn
    negatives = fp + tn

    return {
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall": round(tp / positives, 4) if positives else 0.0,
        "f1_score": round((2 * tp) / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else 0.0,
        "false_positive_rate": round(fp / negatives, 4) if negatives else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _metadata() -> Dict[str, object]:
    return {
        "prediction_definition": PREDICTION_DEFINITION,
        "failure_definition": FAILURE_DEFINITION,
        "forecast_horizon_windows": FORECAST_HORIZON_WINDOWS,
        "forecast_horizon_minutes": int(FORECAST_HORIZON_WINDOWS * BUCKET_MINUTES),
    }


def evaluate_prediction_metrics(
    metrics_df: pd.DataFrame,
    predictor: Predictor = predict_failure_from_metrics,
) -> Dict[str, Dict[str, object]]:
    """Backtest HIGH/CRITICAL predictions without leaking future windows."""
    results: Dict[str, Dict[str, object]] = {}
    for dataset_name in sorted(metrics_df["dataset"].dropna().astype(str).unique()):
        group = (
            metrics_df.loc[metrics_df["dataset"].astype(str) == dataset_name]
            .sort_values("time_bucket")
            .reset_index(drop=True)
        )
        y_true: List[int] = []
        y_pred: List[int] = []
        skipped_current_failures = 0

        # The final horizon cannot be evaluated because there is no full hour
        # of future evidence available to label it.
        for current_index in range(max(0, len(group) - FORECAST_HORIZON_WINDOWS)):
            current = group.iloc[[current_index]]
            if _is_failure(current):
                skipped_current_failures += 1
                continue

            history = group.iloc[: current_index + 1].copy()
            prediction = predictor(history).get(dataset_name, {})
            predicted_failure = str(prediction.get("risk_level", "LOW")).upper() in {"HIGH", "CRITICAL"}
            future = group.iloc[current_index + 1: current_index + 1 + FORECAST_HORIZON_WINDOWS]
            actual_failure = _is_failure(future)
            y_pred.append(int(predicted_failure))
            y_true.append(int(actual_failure))

        summary: Dict[str, object] = {
            **_metadata(),
            "windows_evaluated": len(y_true),
            "actual_failure_windows": int(sum(y_true)),
            "predicted_failure_windows": int(sum(y_pred)),
            "skipped_current_failure_windows": skipped_current_failures,
        }
        summary.update(_metric_summary(y_true, y_pred))

        if not any(y_true):
            summary.update({
                "status": "not_applicable",
                "reason": "No actual future failure windows meet the defined threshold.",
                "precision": None,
                "recall": None,
                "f1_score": None,
                "false_positive_rate": None,
            })
        else:
            summary.update({"status": "ok", "reason": None})
        results[dataset_name] = summary
    return results


def run_prediction_backtest(
    metrics_path: str | Path = METRICS_PATH,
    output_path: str | Path = OUTPUT_PATH,
) -> Dict[str, Dict[str, object]]:
    """Evaluate bundled metrics and persist a reviewable JSON artifact."""
    metrics_file = Path(metrics_path)
    if not metrics_file.is_absolute():
        metrics_file = REPO_ROOT / metrics_file
    output_file = Path(output_path)
    if not output_file.is_absolute():
        output_file = REPO_ROOT / output_file

    results = evaluate_prediction_metrics(pd.read_csv(metrics_file))
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_prediction_backtest(), indent=2))
