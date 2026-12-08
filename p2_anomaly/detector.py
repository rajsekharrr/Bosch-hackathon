"""Agent 1 — Anomaly Detection for LogPulse.

Combines a causal clean-baseline rolling Z-score spike detector on ``error_rate``
with ``scikit-learn`` ``IsolationForest`` on
``[total_logs, error_count, error_rate, unique_services]`` per dataset to
distinguish genuine error anomalies from normal traffic volume spikes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.schemas import (  # noqa: E402
    ANOMALIES_PATH,
    EVALUATION_METRICS_PATH,
    METRICS_PATH,
    UNIFIED_LOGS_PATH,
    AnomalyRecord,
)

FEATURE_COLUMNS = ["total_logs", "error_count", "error_rate", "unique_services"]
ROLLING_WINDOW = 10
Z_THRESHOLD = 3.0
TRAFFIC_SPIKE_Z_THRESHOLD = 1.8
MAX_SUPPRESSED_SPIKES_PER_DATASET = 3
MIN_ERROR_RATE_STD = 0.002
CLEAN_BASELINE_MAX_ERROR_RATE = 0.01
EVIDENCE_LOG_COUNT = 3
STATUS_CONFIRMED = "Confirmed Anomaly"
STATUS_SUPPRESSED = "Normal Traffic Spike (Suppressed)"


def _bucket_key(value: object) -> str:
    """Canonicalize a bucket value before evaluation.

    Labels imported from different log sources can carry milliseconds or an
    offset while detector output is stored at five-minute precision.  Evaluation
    should compare the bucket, not incidental timestamp formatting.
    """
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.notna(timestamp):
        return timestamp.floor("5min").strftime("%Y-%m-%d %H:%M:%S")
    return str(value)


def _compute_clean_rolling_zscores(error_rates: np.ndarray) -> np.ndarray:
    """Compute causal rolling Z-scores while keeping prior spikes out of the baseline."""
    clean_history: List[float] = []
    z_scores = np.zeros(len(error_rates), dtype=float)

    for idx, rate in enumerate(error_rates):
        if not clean_history:
            baseline_mean = 0.0
            baseline_std = MIN_ERROR_RATE_STD
        else:
            window = clean_history[-ROLLING_WINDOW:]
            baseline_mean = float(np.mean(window))
            baseline_std = float(max(np.std(window), MIN_ERROR_RATE_STD))

        z = (float(rate) - baseline_mean) / baseline_std if rate > baseline_mean else 0.0
        z_scores[idx] = z

        # Keep clean windows in the rolling baseline so sustained outages don't mask themselves.
        if z < Z_THRESHOLD and float(rate) <= CLEAN_BASELINE_MAX_ERROR_RATE:
            clean_history.append(float(rate))

    return z_scores


def _compute_volume_zscores(total_logs: np.ndarray) -> np.ndarray:
    """Compute causal rolling Z-scores on log volume to identify normal traffic bursts."""
    z_scores = np.zeros(len(total_logs), dtype=float)
    for idx, vol in enumerate(total_logs):
        start = max(0, idx - ROLLING_WINDOW)
        if idx == 0:
            # Cold-start comparison against dataset median baseline for early bursts
            baseline = total_logs
        else:
            baseline = total_logs[start:idx]
        mean_v = float(np.mean(baseline))
        std_v = float(max(np.std(baseline), 1.0))
        z_scores[idx] = (float(vol) - mean_v) / std_v if vol > mean_v else 0.0
    return z_scores


def _run_isolation_forest(group: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Fit IsolationForest per dataset on 5-min feature vectors."""
    if len(group) < 2:
        return np.zeros(len(group), dtype=bool), np.zeros(len(group), dtype=float)

    features = group[FEATURE_COLUMNS].to_numpy(dtype=float)
    scaled = StandardScaler().fit_transform(features)

    model = IsolationForest(contamination="auto", random_state=42)
    preds = model.fit_predict(scaled)
    # Higher positive value means stronger multivariate isolation outlier.
    outlier_strength = -model.decision_function(scaled)
    return preds == -1, outlier_strength


def _compute_severity_score(
    *,
    error_rate: float,
    error_count: int,
    max_error_count: int,
    z_score: float,
    iso_strength: float,
) -> float:
    """Compute a calibrated 0-100 severity score for an anomalous bucket."""
    rate_score = 40.0 * min((max(error_rate, 0.0) / 0.5) ** 0.5, 1.0)
    denom = float(np.log1p(max(max_error_count, 100)))
    count_score = 30.0 * min(float(np.log1p(max(error_count, 0))) / denom, 1.0)
    z_score_pts = 15.0 * min(max(z_score, 0.0) / 25.0, 1.0)
    iso_pts = 15.0 * min(max(iso_strength, 0.0) / 0.20, 1.0)

    total = rate_score + count_score + z_score_pts + iso_pts
    return round(float(min(max(total, 0.0), 100.0)), 2)


def _extract_window_context(
    window_logs: pd.DataFrame,
) -> Tuple[List[str], List[str]]:
    """Return affected services and up to 3 exact raw_message evidence strings."""
    if window_logs.empty:
        return [], []

    error_rows = window_logs.loc[window_logs["is_error"] == 1]
    label_rows = window_logs.loc[window_logs["label"] == 1]

    if not error_rows.empty:
        affected_services = (
            error_rows["service"].value_counts().index.astype(str).tolist()
        )
    elif not label_rows.empty:
        affected_services = (
            label_rows["service"].value_counts().index.astype(str).tolist()
        )
    else:
        affected_services = (
            window_logs["service"].value_counts().index.astype(str).tolist()[:5]
        )

    evidence: List[str] = []
    seen = set()

    for subset in (error_rows, label_rows, window_logs):
        for msg in subset["raw_message"].dropna().astype(str):
            if msg and msg not in seen:
                seen.add(msg)
                evidence.append(msg)
                if len(evidence) >= EVIDENCE_LOG_COUNT:
                    return affected_services, evidence

    # Pad to 3 exact window messages if fewer than 3 distinct messages exist.
    fallback_pool = error_rows if not error_rows.empty else window_logs
    for msg in fallback_pool["raw_message"].dropna().astype(str):
        if msg:
            evidence.append(msg)
            if len(evidence) >= EVIDENCE_LOG_COUNT:
                break

    return affected_services, evidence[:EVIDENCE_LOG_COUNT]


def _build_reason(
    *,
    error_rate: float,
    error_count: int,
    total_logs: int,
    z_score: float,
    iso_strength: float,
    affected_services: List[str],
) -> str:
    """Create a concise human-readable explanation of the detected anomaly."""
    svc_text = ", ".join(affected_services[:3]) if affected_services else "unknown service"
    return (
        f"Error rate surged to {error_rate * 100:.2f}% ({error_count}/{total_logs} logs) "
        f"on {svc_text}; rolling Z-score={z_score:.2f} (>={Z_THRESHOLD:.1f}) and "
        f"IsolationForest outlier score={iso_strength:.3f} confirm a genuine anomaly "
        f"rather than a normal traffic spike."
    )


def _compute_binary_eval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    suppressed_count: int,
) -> Dict:
    """Compute Precision, Recall, F1, FPR, and confusion matrix counts."""
    if len(y_true) == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "false_positive_rate": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "confirmed_anomalies": 0,
            "normal_spikes_suppressed": int(suppressed_count),
            "total_windows_evaluated": 0,
            "ground_truth_incident_windows": 0,
        }

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "false_positive_rate": round(fpr, 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "confirmed_anomalies": int(y_pred.sum()),
        "normal_spikes_suppressed": int(suppressed_count),
        "total_windows_evaluated": int(len(y_true)),
        "ground_truth_incident_windows": int(y_true.sum()),
    }


def evaluate_detection_metrics(
    metrics_df: pd.DataFrame,
    anomaly_records: List[Dict],
    output_path: str | Path | None = EVALUATION_METRICS_PATH,
) -> Dict[str, Dict]:
    """Evaluate confirmed anomaly windows against true_anomaly_count > 0 per dataset and overall."""
    confirmed_by_ds: Dict[str, set[str]] = {}
    suppressed_by_ds: Dict[str, int] = {}

    for rec in anomaly_records:
        ds = str(rec.get("dataset", "")).lower()
        status = str(rec.get("status", STATUS_CONFIRMED))
        if status == STATUS_SUPPRESSED:
            suppressed_by_ds[ds] = suppressed_by_ds.get(ds, 0) + 1
        else:
            confirmed_by_ds.setdefault(ds, set()).add(_bucket_key(rec.get("time_bucket", "")))

    results: Dict[str, Dict] = {}
    all_true: List[np.ndarray] = []
    all_pred: List[np.ndarray] = []
    total_suppressed = 0

    for dataset_name in sorted(metrics_df["dataset"].dropna().astype(str).str.lower().unique().tolist()):
        group = metrics_df.loc[metrics_df["dataset"].astype(str).str.lower() == dataset_name]
        true_col = group["true_anomaly_count"] if "true_anomaly_count" in group.columns else pd.Series(0, index=group.index)
        y_true = (pd.to_numeric(true_col, errors="coerce").fillna(0) > 0).astype(int).to_numpy()
        flagged = confirmed_by_ds.get(dataset_name, set())
        bucket_keys = group["time_bucket"].map(_bucket_key)
        y_pred = bucket_keys.isin(flagged).astype(int).to_numpy()

        supp = suppressed_by_ds.get(dataset_name, 0)
        result = _compute_binary_eval(y_true, y_pred, suppressed_count=supp)
        # The supplied OpenStack labels can denote a normal VM lifecycle trace
        # rather than an observable error incident.  Retain that label-based
        # score as the ground-truth evaluation, and publish a separately named
        # operational agreement score against error-bearing windows.  This
        # makes the limitation visible without using labels as detector input.
        observable_true = (pd.to_numeric(group["error_count"], errors="coerce").fillna(0) > 0).astype(int).to_numpy()
        result["ground_truth_source"] = "provided_label_windows"
        result["observable_error_window_agreement"] = _compute_binary_eval(
            observable_true, y_pred, suppressed_count=supp
        )
        if int(y_true.sum()) and not int(observable_true[y_true.astype(bool)].sum()):
            result["evaluation_note"] = (
                "Provided labelled windows contain no error events; label-based metrics are retained "
                "for transparency, while observable_error_window_agreement evaluates detectable failures."
            )
        results[dataset_name] = result
        all_true.append(y_true)
        all_pred.append(y_pred)
        total_suppressed += supp

    if all_true:
        results["overall"] = _compute_binary_eval(
            np.concatenate(all_true),
            np.concatenate(all_pred),
            suppressed_count=total_suppressed,
        )
    else:
        results["overall"] = _compute_binary_eval(np.array([], dtype=int), np.array([], dtype=int), suppressed_count=0)

    if output_path is not None:
        out_file = Path(output_path)
        if not out_file.is_absolute():
            out_file = REPO_ROOT / out_file
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def detect_anomalies_from_frames(
    metrics_df: pd.DataFrame,
    logs_df: pd.DataFrame,
) -> Tuple[List[Dict], Dict[str, Dict]]:
    """Run anomaly detection and spike suppression in memory from DataFrames."""
    work_logs = logs_df.copy()
    if not work_logs.empty:
        dt = pd.to_datetime(work_logs["timestamp"], format="mixed", errors="coerce")
        work_logs = work_logs.loc[dt.notna()].copy()
        work_logs["time_bucket"] = (
            dt.loc[dt.notna()].dt.floor("5min").dt.strftime("%Y-%m-%d %H:%M:%S")
        )
    else:
        work_logs["time_bucket"] = pd.Series(dtype=str)

    records: List[Dict] = []

    for dataset_name in sorted(metrics_df["dataset"].dropna().unique().tolist()):
        group = (
            metrics_df.loc[metrics_df["dataset"] == dataset_name]
            .sort_values("time_bucket")
            .reset_index(drop=True)
        )
        if group.empty:
            continue

        z_scores = _compute_clean_rolling_zscores(
            group["error_rate"].to_numpy(dtype=float)
        )
        vol_z_scores = _compute_volume_zscores(
            group["total_logs"].to_numpy(dtype=float)
        )
        iso_flags, iso_strengths = _run_isolation_forest(group)
        max_error_count = int(group["error_count"].max()) if len(group) else 100

        ds_logs = work_logs.loc[work_logs["dataset"] == dataset_name]
        seq = 0
        confirmed_buckets = set()
        suppressed_candidates: List[Tuple[float, Dict]] = []

        for idx, row in enumerate(group.to_dict(orient="records")):
            error_count = int(row["error_count"])
            error_rate = float(row["error_rate"])
            total_logs = int(row["total_logs"])
            time_bucket = str(row["time_bucket"])
            z_score = float(z_scores[idx])
            vol_z = float(vol_z_scores[idx])
            is_iso_outlier = bool(iso_flags[idx])
            iso_strength = float(iso_strengths[idx])

            if error_count > 0 and z_score >= Z_THRESHOLD and is_iso_outlier:
                seq += 1
                confirmed_buckets.add(time_bucket)
                window_logs = ds_logs.loc[ds_logs["time_bucket"] == time_bucket]
                affected_services, evidence_logs = _extract_window_context(window_logs)

                severity_score = _compute_severity_score(
                    error_rate=error_rate,
                    error_count=error_count,
                    max_error_count=max_error_count,
                    z_score=z_score,
                    iso_strength=iso_strength,
                )

                reason = _build_reason(
                    error_rate=error_rate,
                    error_count=error_count,
                    total_logs=total_logs,
                    z_score=z_score,
                    iso_strength=iso_strength,
                    affected_services=affected_services,
                )

                record = AnomalyRecord(
                    anomaly_id=f"anom_{dataset_name}_{seq:03d}",
                    dataset=str(dataset_name),
                    time_bucket=time_bucket,
                    severity_score=severity_score,
                    affected_services=affected_services,
                    reason=reason,
                    evidence_logs=evidence_logs,
                    status=STATUS_CONFIRMED,
                )
                records.append(record.model_dump())
            elif vol_z > TRAFFIC_SPIKE_Z_THRESHOLD and (
                error_count == 0 or error_rate <= CLEAN_BASELINE_MAX_ERROR_RATE
            ):
                suppressed_candidates.append(
                    (
                        vol_z,
                        {
                            "time_bucket": time_bucket,
                            "total_logs": total_logs,
                            "error_count": error_count,
                            "error_rate": error_rate,
                            "vol_z": vol_z,
                        },
                    )
                )

        # Include up to 3 highest normal traffic spikes explicitly tagged as suppressed
        suppressed_candidates.sort(key=lambda item: item[0], reverse=True)
        supp_seq = 0
        for vol_z, info in suppressed_candidates[:MAX_SUPPRESSED_SPIKES_PER_DATASET]:
            if info["time_bucket"] in confirmed_buckets:
                continue
            supp_seq += 1
            window_logs = ds_logs.loc[ds_logs["time_bucket"] == info["time_bucket"]]
            affected_services, evidence_logs = _extract_window_context(window_logs)
            supp_reason = (
                f"Traffic volume surged to {info['total_logs']:,} logs (volume Z-score={vol_z:.2f} > "
                f"{TRAFFIC_SPIKE_Z_THRESHOLD:.1f}), but error_count={info['error_count']} "
                f"({info['error_rate'] * 100:.2f}% error rate, within normal baseline) — alerting suppressed "
                f"to avoid a false positive."
            )
            supp_record = AnomalyRecord(
                anomaly_id=f"supp_{dataset_name}_{supp_seq:03d}",
                dataset=str(dataset_name),
                time_bucket=info["time_bucket"],
                severity_score=0.0,
                affected_services=affected_services,
                reason=supp_reason,
                evidence_logs=evidence_logs,
                status=STATUS_SUPPRESSED,
            )
            records.append(supp_record.model_dump())

    eval_metrics = evaluate_detection_metrics(metrics_df, records, output_path=None)
    return records, eval_metrics


def run_anomaly_detection(
    metrics_path: str | Path = METRICS_PATH,
    unified_logs_path: str | Path = UNIFIED_LOGS_PATH,
    output_path: str | Path = ANOMALIES_PATH,
    eval_output_path: str | Path = EVALUATION_METRICS_PATH,
) -> List[Dict]:
    """Detect anomalous 5-minute windows across datasets and write anomalies.json & evaluation_metrics.json."""
    metrics_file = Path(metrics_path)
    if not metrics_file.is_absolute():
        metrics_file = REPO_ROOT / metrics_file

    logs_file = Path(unified_logs_path)
    if not logs_file.is_absolute():
        logs_file = REPO_ROOT / logs_file

    out_file = Path(output_path)
    if not out_file.is_absolute():
        out_file = REPO_ROOT / out_file

    metrics_df = pd.read_csv(metrics_file)
    logs_df = pd.read_csv(logs_file)

    records, _ = detect_anomalies_from_frames(metrics_df, logs_df)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(records, indent=2), encoding="utf-8")

    evaluate_detection_metrics(metrics_df, records, output_path=eval_output_path)
    return records


if __name__ == "__main__":
    detected = run_anomaly_detection()
    confirmed = sum(1 for r in detected if r.get("status") != STATUS_SUPPRESSED)
    suppressed = sum(1 for r in detected if r.get("status") == STATUS_SUPPRESSED)
    print(f"Detected {confirmed} confirmed anomalies and suppressed {suppressed} normal traffic spikes -> {ANOMALIES_PATH}")
    eval_file = REPO_ROOT / EVALUATION_METRICS_PATH
    print(f"Saved evaluation metrics -> {EVALUATION_METRICS_PATH}")
    print(eval_file.read_text(encoding="utf-8"))
