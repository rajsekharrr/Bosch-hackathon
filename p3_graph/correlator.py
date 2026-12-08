"""Agent 3 — Event Correlator & Root Cause Evidence Graph for LogPulse.

Scans error/abnormal log rows per dataset for cross-service cascades, where
service A errors 1–300 seconds before service B errors, and aggregates them
into a directed ``networkx.DiGraph``. Edge weights count cascade occurrences,
carry the average lag and a representative log pair. Nodes are tagged as
``root_cause``, ``propagator`` or ``victim`` from net propagation direction
and how early each service started failing. Output goes to ``rca_graph.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import networkx as nx
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.schemas import (  # noqa: E402
    RCA_GRAPH_PATH,
    UNIFIED_LOGS_PATH,
    RCAGraph,
)

MIN_LAG_SEC = 1.0
MAX_LAG_SEC = 300.0
SNIPPET_MSG_CHARS = 160
EVIDENCE_PAIRS_PER_EDGE = 3
MAX_TIMELINE_EVENTS = 60
ROOT_SCORE_RATIO = 0.8
MAX_ROOT_CAUSES = 2
INCIDENT_LEVELS = {"WARNING", "WARN", "ERROR", "FATAL", "CRITICAL", "SEVERE", "ALERT", "EMERGENCY"}


def _truncate(message: str, limit: int = SNIPPET_MSG_CHARS) -> str:
    message = str(message).strip()
    return message if len(message) <= limit else message[: limit - 3] + "..."


def _find_cascade_pairs(errors: pd.DataFrame) -> pd.DataFrame:
    """For every error on service A, pair it with the first error on each
    other service B occurring 1–300 s later."""
    pair_frames: List[pd.DataFrame] = []
    by_service = {
        service: group.reset_index(drop=True)
        for service, group in errors.groupby("service", sort=True)
    }

    for src_service, src in by_service.items():
        src_t = src["t"].to_numpy()
        for dst_service, dst in by_service.items():
            if dst_service == src_service:
                continue
            dst_t = dst["t"].to_numpy()
            idx = np.searchsorted(dst_t, src_t + MIN_LAG_SEC, side="left")
            in_range = idx < len(dst_t)
            lag = np.full(len(src_t), np.inf)
            lag[in_range] = dst_t[idx[in_range]] - src_t[in_range]
            hit = lag <= MAX_LAG_SEC
            if not hit.any():
                continue
            src_hit = src.loc[hit]
            dst_hit = dst.iloc[idx[hit]]
            pair_frames.append(
                pd.DataFrame(
                    {
                        "source": src_service,
                        "target": dst_service,
                        "lag_sec": lag[hit],
                        "src_log_id": src_hit["log_id"].to_numpy(),
                        "dst_log_id": dst_hit["log_id"].to_numpy(),
                        "src_t": src_hit["t"].to_numpy(),
                        "src_msg": src_hit["raw_message"].to_numpy(),
                        "dst_msg": dst_hit["raw_message"].to_numpy(),
                    }
                )
            )

    if not pair_frames:
        return pd.DataFrame(
            columns=[
                "source", "target", "lag_sec", "src_log_id", "dst_log_id",
                "src_t", "src_msg", "dst_msg",
            ]
        )
    return pd.concat(pair_frames, ignore_index=True).sort_values("src_t")


def _assign_roles(
    graph: nx.DiGraph, first_error_t: Dict[str, float]
) -> tuple[Dict[str, str], List[str]]:
    """Score services by net outward propagation plus earliness and tag roles."""
    services = list(graph.nodes)
    ordered_by_time = sorted(services, key=lambda s: first_error_t[s])
    n = len(services)
    earliness = {
        s: (1.0 - rank / (n - 1)) if n > 1 else 1.0
        for rank, s in enumerate(ordered_by_time)
    }

    out_w = {s: graph.out_degree(s, weight="weight") for s in services}
    in_w = {s: graph.in_degree(s, weight="weight") for s in services}
    score: Dict[str, float] = {}
    for s in services:
        total = out_w[s] + in_w[s]
        net = (out_w[s] - in_w[s]) / total if total else 0.0
        score[s] = net + 0.5 * earliness[s]

    candidates = sorted(
        (s for s in services if out_w[s] > in_w[s]),
        key=lambda s: score[s],
        reverse=True,
    )
    if candidates:
        top = score[candidates[0]]
        root_causes = [
            s for s in candidates if score[s] >= ROOT_SCORE_RATIO * top
        ][:MAX_ROOT_CAUSES]
    else:
        # No net emitter (e.g. no edges at all): fall back to earliest failure.
        root_causes = ordered_by_time[:1]

    roles: Dict[str, str] = {}
    for s in services:
        if s in root_causes:
            roles[s] = "root_cause"
        elif out_w[s] > 0 and in_w[s] > 0:
            roles[s] = "propagator"
        elif out_w[s] > 0:
            # Emits cascades but was not selected as a primary root cause.
            roles[s] = "propagator"
        else:
            roles[s] = "victim"
    return roles, root_causes


def _build_dataset_graph(errors: pd.DataFrame) -> Dict:
    errors = errors.sort_values("t").reset_index(drop=True)
    pairs = _find_cascade_pairs(errors)

    graph = nx.DiGraph()
    service_stats = errors.groupby("service").agg(
        error_count=("log_id", "size"),
        first_t=("t", "min"),
    )
    first_ts = errors.groupby("service")["timestamp"].first()
    for service, row in service_stats.iterrows():
        graph.add_node(str(service), error_count=int(row["error_count"]))

    edge_evidence: Dict[tuple, pd.DataFrame] = {}
    for (src, dst), group in pairs.groupby(["source", "target"], sort=False):
        first = group.iloc[0]
        graph.add_edge(
            src,
            dst,
            weight=int(len(group)),
            avg_lag_sec=round(float(group["lag_sec"].mean()), 3),
            evidence_snippet=(
                f"{src}: {_truncate(first['src_msg'])} -> "
                f"{dst}: {_truncate(first['dst_msg'])}"
            ),
        )
        edge_evidence[(src, dst)] = group.head(EVIDENCE_PAIRS_PER_EDGE)

    first_error_t = {str(s): float(t) for s, t in service_stats["first_t"].items()}
    roles, root_causes = _assign_roles(graph, first_error_t)
    max_errors = max(int(service_stats["error_count"].max()), 1)

    nodes = [
        {
            "id": service,
            "label": service,
            "type": "service",
            "error_count": graph.nodes[service]["error_count"],
            "severity": round(graph.nodes[service]["error_count"] / max_errors, 4),
            "role": roles[service],
            "is_root_cause": roles[service] == "root_cause",
            "first_error_time": str(first_ts[service]),
        }
        for service in sorted(graph.nodes, key=lambda s: first_error_t[s])
    ]
    edges = [
        {
            "source": src,
            "target": dst,
            "weight": data["weight"],
            "relation": "propagates_to",
            "avg_lag_sec": data["avg_lag_sec"],
            "evidence_snippet": data["evidence_snippet"],
        }
        for src, dst, data in sorted(
            graph.edges(data=True), key=lambda e: e[2]["weight"], reverse=True
        )
    ]

    # Timeline: each service's first error plus the earliest cascade pairs per edge.
    key_ids = set(errors.groupby("service")["log_id"].first())
    for group in edge_evidence.values():
        key_ids.update(group["src_log_id"])
        key_ids.update(group["dst_log_id"])
    key_rows = errors.loc[errors["log_id"].isin(key_ids)].head(MAX_TIMELINE_EVENTS)
    timeline_events = [
        {
            "timestamp": str(row.timestamp),
            "service": str(row.service),
            "level": str(row.level),
            "raw_message": str(row.raw_message),
            "event": str(row.raw_message),
            "severity": str(row.level),
        }
        for row in key_rows.itertuples(index=False)
    ]

    payload = {
        "nodes": nodes,
        "edges": edges,
        "root_cause_services": root_causes,
        "timeline_events": timeline_events,
    }
    RCAGraph.model_validate(payload)
    return payload


def build_rca_graph_from_df(logs_df: pd.DataFrame) -> Dict[str, Dict]:
    """Correlate cross-service error cascades directly from a unified logs DataFrame."""
    if logs_df.empty:
        return {}

    # Labels are useful ground-truth context, but they are not themselves
    # incident evidence.  In the OpenStack source, for example, labelled rows
    # can be routine INFO lifecycle events that precede an unrelated failure
    # by days.  Prefer severity-relevant events whenever they exist for a
    # dataset; only fall back to labels when the dataset contains no warning
    # or error-level signal at all.
    normalized_levels = logs_df["level"].fillna("").astype(str).str.upper()
    hard_failures = logs_df["is_error"].astype(int) == 1
    severity_relevant = hard_failures | normalized_levels.isin(INCIDENT_LEVELS)
    abnormal_parts: List[pd.DataFrame] = []
    for dataset_name, group in logs_df.groupby("dataset", sort=False):
        # An actual ERROR/FATAL signal is stronger and more temporally
        # specific than warning chatter.  Use warnings only for inputs that
        # have no hard failures, otherwise a much older warning can become an
        # accidental root cause for a later outage.
        failures = group.loc[hard_failures.loc[group.index]]
        relevant = group.loc[severity_relevant.loc[group.index]]
        if not failures.empty:
            abnormal_parts.append(failures)
        elif not relevant.empty:
            abnormal_parts.append(relevant)
        else:
            # Some imported formats provide only labels.  Preserve a useful
            # graph for those inputs without allowing labels to override real
            # error evidence in mixed datasets.
            abnormal_parts.append(group.loc[group["label"].astype(int) == 1])
    abnormal = (
        pd.concat(abnormal_parts, ignore_index=False).copy()
        if abnormal_parts else logs_df.iloc[0:0].copy()
    )
    if not abnormal.empty:
        abnormal["t"] = (
            pd.to_datetime(abnormal["timestamp"], format="mixed")
            - pd.Timestamp("1970-01-01")
        ).dt.total_seconds()
    else:
        abnormal["t"] = pd.Series(dtype=float)

    graphs: Dict[str, Dict] = {}
    for dataset_name in sorted(logs_df["dataset"].dropna().unique().tolist()):
        errors = abnormal.loc[abnormal["dataset"] == dataset_name]
        if errors.empty:
            graphs[str(dataset_name)] = {
                "nodes": [],
                "edges": [],
                "root_cause_services": [],
                "timeline_events": [],
            }
            continue
        graphs[str(dataset_name)] = _build_dataset_graph(errors)
    return graphs


def build_rca_graph(
    logs_path: str | Path = UNIFIED_LOGS_PATH,
    output_path: str | Path = RCA_GRAPH_PATH,
) -> Dict[str, Dict]:
    """Correlate cross-service error cascades and write rca_graph.json."""
    logs_file = Path(logs_path)
    if not logs_file.is_absolute():
        logs_file = REPO_ROOT / logs_file

    out_file = Path(output_path)
    if not out_file.is_absolute():
        out_file = REPO_ROOT / out_file

    logs_df = pd.read_csv(logs_file)
    graphs = build_rca_graph_from_df(logs_df)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(graphs, indent=2), encoding="utf-8")
    return graphs


if __name__ == "__main__":
    results = build_rca_graph()
    for name, g in results.items():
        print(
            f"{name}: {len(g['nodes'])} nodes, {len(g['edges'])} edges, "
            f"root causes {g['root_cause_services']}"
        )
    print(f"-> {RCA_GRAPH_PATH}")
