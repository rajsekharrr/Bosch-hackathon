"""Data access layer for the P4 agents.

Reads upstream artifacts via the canonical paths in ``shared.schemas`` and,
whenever an upstream JSON (P2 anomalies / predictions, P3 RCA graph) is
missing or unreadable, computes a lightweight fallback directly from
``metrics_5min.csv`` / ``unified_logs.csv`` so the demo never crashes.

Every loader returns ``(payload, source)`` where ``source`` is either the
upstream file name (e.g. ``"anomalies.json"``) or ``"fallback:<csv>"``.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.schemas import (  # noqa: E402
    ADVISOR_REPORT_PATH,
    ANOMALIES_PATH,
    EVALUATION_METRICS_PATH,
    METRICS_PATH,
    PREDICTIONS_PATH,
    RCA_GRAPH_PATH,
    UNIFIED_LOGS_PATH,
)

DATASETS = ("bgl", "openstack")
DISPLAY_NAMES = {"bgl": "BGL", "openstack": "OpenStack", "custom_upload": "Custom Upload"}
_CUSTOM_STORE: Dict[str, Dict[str, Any]] = {}

# Fallback tuning (only used when upstream JSONs are absent)
FALLBACK_Z_THRESHOLD = 3.0
FALLBACK_TRAILING_BUCKETS = 12
FALLBACK_EVIDENCE_PER_ANOMALY = 3


def resolve(rel_path: str) -> Path:
    """Resolve a ``shared.schemas`` path against the repository root."""
    return REPO_ROOT / rel_path


def register_custom_dataset(
    dataset: str,
    *,
    logs_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    anomalies: Optional[List[Dict[str, Any]]] = None,
    prediction: Optional[Dict[str, Any]] = None,
    rca: Optional[Dict[str, Any]] = None,
    report: Optional[Dict[str, Any]] = None,
    display: Optional[str] = None,
) -> str:
    """Register an in-memory custom dataset so P4 workflow and Q&A work on uploads."""
    key = (dataset or "custom_upload").strip().lower()
    logs_copy = logs_df.copy()
    if not logs_copy.empty:
        logs_copy["dataset"] = key
        logs_copy["raw_message"] = logs_copy["raw_message"].fillna("").astype(str)
    metrics_copy = metrics_df.copy()
    if not metrics_copy.empty:
        metrics_copy["dataset"] = key
    _CUSTOM_STORE[key] = {
        "logs": logs_copy,
        "metrics": metrics_copy,
        "anomalies": anomalies,
        "prediction": prediction,
        "rca": rca,
        "report": report,
    }
    if display:
        DISPLAY_NAMES[key] = display
    return key


def normalize_dataset(dataset: str) -> str:
    """Map any casing ("OpenStack", "BGL", " bgl ", or registered custom) to canonical lowercase key."""
    key = (dataset or "").strip().lower()
    if key in DATASETS or key in _CUSTOM_STORE:
        return key
    raise ValueError(f"Unknown dataset {dataset!r}; expected one of {list(DATASETS) + list(_CUSTOM_STORE)}")


def display_name(dataset: str) -> str:
    return DISPLAY_NAMES.get(normalize_dataset(dataset), dataset)


def _read_json(rel_path: str) -> Optional[Any]:
    path = resolve(rel_path)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _lower_keys(payload: Any) -> Any:
    if isinstance(payload, dict):
        return {str(k).lower(): v for k, v in payload.items()}
    return payload


# ---------------------------------------------------------------------------
# CSV sources (P1)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_metrics() -> pd.DataFrame:
    df = pd.read_csv(resolve(METRICS_PATH))
    df["dataset"] = df["dataset"].str.lower()
    return df


@lru_cache(maxsize=1)
def load_logs() -> pd.DataFrame:
    df = pd.read_csv(resolve(UNIFIED_LOGS_PATH), dtype={"log_id": str})
    df["dataset"] = df["dataset"].str.lower()
    df["raw_message"] = df["raw_message"].fillna("").astype(str)
    return df


def metrics_for(dataset: str) -> pd.DataFrame:
    ds = normalize_dataset(dataset)
    if ds in _CUSTOM_STORE:
        return _CUSTOM_STORE[ds]["metrics"].sort_values("time_bucket").reset_index(drop=True)
    return load_metrics().loc[lambda d: d["dataset"] == ds].sort_values("time_bucket").reset_index(drop=True)


def logs_for(dataset: str) -> pd.DataFrame:
    ds = normalize_dataset(dataset)
    if ds in _CUSTOM_STORE:
        return _CUSTOM_STORE[ds]["logs"]
    return load_logs().loc[lambda d: d["dataset"] == ds]


def find_log_citations(dataset: str, messages: List[str], limit: int = 5) -> List[str]:
    """Return ``log_id | timestamp | service | level | message`` for the first match of each message."""
    logs = logs_for(dataset)
    citations: List[str] = []
    seen = set()
    for msg in messages:
        if not msg or msg in seen:
            continue
        seen.add(msg)
        hit = logs[logs["raw_message"] == msg]
        if hit.empty:
            continue
        # Prefer the error-level occurrence so a repeated line never cites normal activity.
        row = hit.sort_values("is_error", ascending=False, kind="stable").iloc[0]
        citations.append(format_log_citation(row))
        if len(citations) >= limit:
            break
    return citations


def format_log_citation(row: pd.Series, max_chars: int = 160) -> str:
    msg = str(row["raw_message"])
    if len(msg) > max_chars:
        msg = msg[: max_chars - 3] + "..."
    return f"{row['log_id']} | {row['timestamp']} | {row['service']} | {row['level']} | {msg}"


# ---------------------------------------------------------------------------
# P2: anomalies.json (list of AnomalyRecord dicts)
# ---------------------------------------------------------------------------
def load_anomalies(dataset: str) -> Tuple[List[Dict[str, Any]], str]:
    ds = normalize_dataset(dataset)
    if ds in _CUSTOM_STORE and isinstance(_CUSTOM_STORE[ds].get("anomalies"), list):
        return _CUSTOM_STORE[ds]["anomalies"], "upload:in_memory"
    payload = _read_json(ANOMALIES_PATH)
    if isinstance(payload, list):
        records = [
            r for r in payload
            if isinstance(r, dict) and str(r.get("dataset", "")).lower() == ds and r.get("time_bucket")
        ]
        return records, Path(ANOMALIES_PATH).name
    return _fallback_anomalies(ds), "fallback:metrics_5min.csv+unified_logs.csv"


def _fallback_anomalies(ds: str) -> List[Dict[str, Any]]:
    m = metrics_for(ds)
    if m.empty:
        return []
    rate = m["error_rate"].astype(float)
    std = rate.std(ddof=0) or 1e-9
    z = (rate - rate.mean()) / std
    flagged = m[(z >= FALLBACK_Z_THRESHOLD) & (m["error_count"] > 0)]
    if flagged.empty:  # still surface the worst error bucket so the advisor has something
        flagged = m[m["error_count"] > 0].nlargest(1, "error_rate")
    logs = logs_for(ds)
    errors = logs[logs["is_error"] == 1].copy()
    errors["bucket"] = pd.to_datetime(errors["timestamp"], format="mixed").dt.floor("5min").dt.strftime("%Y-%m-%d %H:%M:%S")
    max_z = max(float(z.max()), 1.0)
    out: List[Dict[str, Any]] = []
    for i, (idx, row) in enumerate(flagged.iterrows(), start=1):
        window = errors[errors["bucket"] == row["time_bucket"]]
        out.append(
            {
                "anomaly_id": f"fallback_{ds}_{i:03d}",
                "dataset": ds,
                "time_bucket": row["time_bucket"],
                "severity_score": round(min(100.0, 100.0 * float(z.loc[idx]) / max_z), 2),
                "affected_services": sorted(window["service"].unique().tolist()),
                "reason": (
                    f"[fallback] error_rate {row['error_rate']:.2%} ({int(row['error_count'])}/{int(row['total_logs'])} logs), "
                    f"global z-score {float(z.loc[idx]):.2f}"
                ),
                "evidence_logs": window["raw_message"].head(FALLBACK_EVIDENCE_PER_ANOMALY).tolist(),
            }
        )
    return out


# ---------------------------------------------------------------------------
# P2: predictions.json (dict keyed by dataset -> DatasetPrediction)
# ---------------------------------------------------------------------------
def load_prediction(dataset: str) -> Tuple[Dict[str, Any], str]:
    ds = normalize_dataset(dataset)
    if ds in _CUSTOM_STORE and isinstance(_CUSTOM_STORE[ds].get("prediction"), dict):
        return _CUSTOM_STORE[ds]["prediction"], "upload:in_memory"
    payload = _lower_keys(_read_json(PREDICTIONS_PATH))
    if isinstance(payload, dict) and isinstance(payload.get(ds), dict):
        return payload[ds], Path(PREDICTIONS_PATH).name
    return _fallback_prediction(ds), "fallback:metrics_5min.csv"


def _fallback_prediction(ds: str) -> Dict[str, Any]:
    tail = metrics_for(ds).tail(FALLBACK_TRAILING_BUCKETS)
    rate = tail["error_rate"].astype(float).to_numpy()
    slope = float(np.polyfit(np.arange(len(rate)), rate, 1)[0]) if len(rate) >= 2 else 0.0
    ema = float(pd.Series(rate).ewm(span=4, adjust=False).mean().iloc[-1]) if len(rate) else 0.0
    prob = float(np.clip(ema * 5 + max(slope, 0.0) * 20, 0.0, 1.0))
    level = "CRITICAL" if prob >= 0.8 else "HIGH" if prob >= 0.6 else "MEDIUM" if prob >= 0.3 else "LOW"
    return {
        "risk_level": level,
        "failure_probability": round(prob, 4),
        "time_to_failure_minutes": None,
        "trend_slope": round(slope, 6),
        "drivers": [f"[fallback] trailing EMA error rate {ema:.2%}, slope {slope:+.5f}/bucket over last {len(rate)} buckets."],
    }


# ---------------------------------------------------------------------------
# P3: rca_graph.json (dict keyed by dataset -> RCAGraph)
# ---------------------------------------------------------------------------
def load_rca(dataset: str) -> Tuple[Dict[str, Any], str]:
    ds = normalize_dataset(dataset)
    if ds in _CUSTOM_STORE and isinstance(_CUSTOM_STORE[ds].get("rca"), dict):
        return _CUSTOM_STORE[ds]["rca"], "upload:in_memory"
    payload = _lower_keys(_read_json(RCA_GRAPH_PATH))
    if isinstance(payload, dict) and isinstance(payload.get(ds), dict):
        return payload[ds], Path(RCA_GRAPH_PATH).name
    return _fallback_rca(ds), "fallback:unified_logs.csv"


def _fallback_rca(ds: str) -> Dict[str, Any]:
    """Evidence-only stand-in for P3: same severity priority, and never any cascade edges."""
    logs = logs_for(ds)
    bad = logs[(logs["is_error"] == 1) | logs["level"].isin(["ERROR", "FATAL", "CRITICAL", "SEVERE"])]
    if bad.empty:
        bad = logs[logs["level"] == "WARNING"]
    if bad.empty:
        return {"nodes": [], "edges": [], "root_cause_services": [], "timeline_events": []}
    first = bad.sort_values("timestamp").groupby("service", sort=False).first().sort_values("timestamp")
    counts = bad.groupby("service").size()
    max_count = int(counts.max())
    root = first.index[0]
    nodes = [
        {
            "id": svc,
            "label": svc,
            "type": "service",
            "error_count": int(counts[svc]),
            "severity": round(int(counts[svc]) / max_count, 4),
            "role": "root_cause" if svc == root else "unlinked",
            "is_root_cause": svc == root,
            "first_error_time": row["timestamp"],
        }
        for svc, row in first.iterrows()
    ]
    timeline = [
        {"timestamp": row["timestamp"], "service": svc, "event": row["raw_message"], "severity": row["level"]}
        for svc, row in first.iterrows()
    ]
    # Time order alone does not prove propagation, so no edges are claimed.
    return {"nodes": nodes, "edges": [], "root_cause_services": [root], "timeline_events": timeline}


# ---------------------------------------------------------------------------
# P2: evaluation_metrics.json (optional)
# ---------------------------------------------------------------------------
def load_evaluation(dataset: str) -> Optional[Dict[str, Any]]:
    ds = normalize_dataset(dataset)
    if ds in _CUSTOM_STORE:
        return None
    payload = _lower_keys(_read_json(EVALUATION_METRICS_PATH))
    entry = payload.get(ds) if isinstance(payload, dict) else None
    return entry if isinstance(entry, dict) else None


# ---------------------------------------------------------------------------
# P4: advisor_report.json
# ---------------------------------------------------------------------------
def load_advisor_reports() -> Dict[str, Any]:
    payload = _lower_keys(_read_json(ADVISOR_REPORT_PATH))
    out = dict(payload) if isinstance(payload, dict) else {}
    for k, v in _CUSTOM_STORE.items():
        if isinstance(v.get("report"), dict):
            out[k] = v["report"]
    return out


def write_advisor_reports(reports: Dict[str, Any]) -> Path:
    path = resolve(ADVISOR_REPORT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(reports, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return path
