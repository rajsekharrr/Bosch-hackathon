"""Headless LogPulse runner for local batch analysis and tests.

Two jobs:

* ``--input DIR``: run the full P1 -> P2 -> P3 -> P4 pipeline on every log file in
  DIR (``.log``, ``.txt``, ``.csv``) and write one result folder per file to
  ``--output``. This is how a dataset handed over at demo time is processed
  without the dashboard. The dashboard's Upload / Paste Logs drawer runs the
  same stages interactively.
* ``--rebuild``: regenerate ``data/processed/`` for the built-in OpenStack and
  BGL datasets from the raw LogHub files under ``data/raw/`` (if present).

LLM keys come from the environment (``GEMINI_API_KEY`` / ``GROQ_API_KEY``). Without
them, or with ``LOGPULSE_DISABLE_LLM=1``, the P4 agents use their rule-based path.

Usage:
    python scripts/run_pipeline.py --input /app/input --output /app/output
    python scripts/run_pipeline.py --rebuild
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SUPPORTED_SUFFIXES = {".log", ".txt", ".csv"}
RAW_OPENSTACK = REPO_ROOT / "data" / "raw" / "openstack"
RAW_BGL = REPO_ROOT / "data" / "raw" / "bgl" / "BGL.log"


def dataset_key(path: Path) -> str:
    """Turn a file name into a safe lowercase dataset key, e.g. ``Live Test-1.log`` -> ``live_test_1``."""
    key = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
    return key or "custom_upload"


def _json_default(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def run_on_file(path: Path, out_root: Path, dataset: Optional[str] = None) -> Dict[str, Any]:
    """Run every pipeline stage on one log file and write its results under ``out_root/<dataset>/``."""
    from p1_data.ingest import process_uploaded_log
    from p2_anomaly.detector import STATUS_SUPPRESSED, detect_anomalies_from_frames
    from p2_anomaly.predictor import predict_failure_from_metrics
    from p3_graph.correlator import build_rca_graph_from_df

    ds = dataset or dataset_key(path)
    t0 = time.time()
    logs_df, metrics_df = process_uploaded_log(path.read_bytes(), path.name, dataset_name=ds)
    if logs_df.empty:
        raise ValueError(f"{path.name}: no log lines could be parsed")

    anomalies, eval_metrics = detect_anomalies_from_frames(metrics_df, logs_df)
    prediction = predict_failure_from_metrics(metrics_df).get(ds)
    rca = build_rca_graph_from_df(logs_df).get(ds) or {
        "nodes": [], "edges": [], "root_cause_services": [], "timeline_events": [],
    }

    report: Optional[Dict[str, Any]] = None
    agent_error: Optional[str] = None
    try:
        from p4_agents import register_custom_dataset, run_incident_pipeline

        register_custom_dataset(ds, logs_df=logs_df, metrics_df=metrics_df, anomalies=anomalies,
                                prediction=prediction, rca=rca, display=path.name)
        report = run_incident_pipeline(ds, save=False)
    except Exception as exc:  # noqa: BLE001 - the advisor is optional for a headless run
        agent_error = f"{type(exc).__name__}: {exc}"

    out_dir = out_root / ds
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_df.to_csv(out_dir / "unified_logs.csv", index=False)
    metrics_df.to_csv(out_dir / "metrics_5min.csv", index=False)
    _write_json(out_dir / "anomalies.json", anomalies)
    _write_json(out_dir / "evaluation_metrics.json", eval_metrics)
    _write_json(out_dir / "predictions.json", {ds: prediction})
    _write_json(out_dir / "rca_graph.json", {ds: rca})
    if report is not None:
        _write_json(out_dir / "advisor_report.json", {ds: report})

    confirmed = [a for a in anomalies if a.get("status") != STATUS_SUPPRESSED]
    summary = {
        "dataset": ds,
        "source_file": path.name,
        "log_lines": int(len(logs_df)),
        "error_lines": int(logs_df["is_error"].sum()),
        "windows": int(len(metrics_df)),
        "anomalies": len(confirmed),
        "risk_level": (prediction or {}).get("risk_level"),
        "failure_probability": (prediction or {}).get("failure_probability"),
        "time_to_failure_minutes": (prediction or {}).get("time_to_failure_minutes"),
        "root_cause_services": rca.get("root_cause_services", []),
        "advisor": (report or {}).get("generated_by", "unavailable"),
        "advisor_error": agent_error,
        "seconds": round(time.time() - t0, 2),
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


def run_input_dir(in_dir: Path, out_root: Path) -> List[Dict[str, Any]]:
    files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    results = []
    for f in files:
        try:
            results.append(run_on_file(f, out_root))
        except Exception as exc:  # noqa: BLE001 - keep going so one bad file never blocks the demo
            results.append({"source_file": f.name, "error": f"{type(exc).__name__}: {exc}"})
    return results


def raw_builtin_available() -> bool:
    return RAW_BGL.exists() and (RAW_OPENSTACK / "openstack_abnormal.log").exists()


def rebuild_builtin() -> None:
    """Regenerate data/processed/ for OpenStack and BGL from the raw LogHub files."""
    from p1_data.ingest import main as ingest_main
    from p2_anomaly.detector import run_anomaly_detection
    from p2_anomaly.predictor import run_failure_prediction
    from p3_graph.correlator import build_rca_graph
    from p4_agents.workflow import run_all

    ingest_main()
    run_anomaly_detection()
    run_failure_prediction()
    build_rca_graph()
    run_all(save=True)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="folder of log files to analyse")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "output", help="where per-file results go")
    parser.add_argument("--rebuild", action="store_true", help="rebuild data/processed from data/raw")
    args = parser.parse_args(argv)

    if args.rebuild:
        if not raw_builtin_available():
            print("rebuild skipped: raw OpenStack/BGL files not found under data/raw/")
        else:
            rebuild_builtin()
            print("rebuilt data/processed/ from data/raw/")

    if args.input:
        if not args.input.is_dir():
            print(f"input folder not found: {args.input}")
            return 2
        results = run_input_dir(args.input, args.output)
        for r in results:
            if "error" in r:
                print(f"[FAILED] {r['source_file']}: {r['error']}")
            else:
                print(f"[{r['dataset']}] {r['log_lines']:,} lines, {r['anomalies']} anomalies, "
                      f"risk {r['risk_level']}, root cause {r['root_cause_services'] or '-'}, "
                      f"advisor {r['advisor']} ({r['seconds']}s)")
        if not results:
            print(f"no .log/.txt/.csv files in {args.input}")
        return 1 if any("error" in r for r in results) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
