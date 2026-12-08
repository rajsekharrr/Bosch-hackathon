# LogPulse — AI-Powered Predictive Incident Intelligence

> **Understand the Logs. Predict the Failure. Prevent the Incident.**

> **Final Submission Team:** Rajsekhar Singha Roy · Adithi Sharathkumar · Pavanesh Gundaiah

LogPulse is a collaborative, multi-module predictive incident intelligence platform built for the **Bosch Predictive Incident Intelligence Hackathon**. Instead of waiting for outages and manually grepping through noisy, multi-service logs post-mortem, LogPulse normalizes heterogeneous system logs into a unified time-series schema, separates genuine error anomalies from harmless traffic bursts, forecasts failure risk trajectories, and connects directly to downstream root-cause graph analysis, multi-agent AI remediation, and an interactive dashboard.

---

## System Architecture

LogPulse is organized into four decoupled layers wired together by strict Pydantic contracts in [`shared/schemas.py`](shared/schemas.py) so all five team members can build in parallel with zero merge conflicts:

```mermaid
flowchart TB
    subgraph L1["1. Data Ingestion Layer — p1_data (Implemented)"]
        direction LR
        RAW["Raw Logs (OpenStack, BGL)"] --> INGEST["ingest.py (Normalize & 5m Buckets)"]
        INGEST --> DATA1["unified_logs.csv (60,432 rows)"]
        INGEST --> DATA2["metrics_5min.csv (126 buckets)"]
    end

    subgraph L2["2. Anomaly & Forecasting Layer — p2_anomaly (Implemented)"]
        direction LR
        DET["detector.py (Z-Score + IsoForest)"] --> ANOM["anomalies.json (14 windows)"]
        PRED["predictor.py (Polyfit + EMA)"] --> FCAST["predictions.json (Risk & TTF)"]
    end

    subgraph L3["3. RCA Graph & AI Advisor — p3_graph & p4_agents (Implemented)"]
        direction LR
        RCA["p3_graph (Service RCA Graph)"] --> RJSON["rca_graph.json"]
        RJSON --> ADV["p4_agents (LangGraph Advisor)"]
        ADV --> AJSON["advisor_report.json"]
    end

    subgraph L4["4. Interactive Dashboard — p5_ui (Implemented)"]
        direction LR
        UI["Streamlit + Plotly UI (Timeline, Risk Gauge, RCA Graph & Log Q&A)"]
    end

    L1 -->|"shared/schemas.py CSV Contracts"| L2
    L2 -->|"shared/schemas.py JSON Contracts"| L3
    L3 -->|"RCA & Advisor Payloads"| L4
```

### How the Implemented Intelligence Pipeline Works

1. **Unified Ingestion & 5-Minute Feature Aggregation (`p1_data/ingest.py`)**
   - Normalizes OpenStack logs (`openstack_normal1.log`, `openstack_normal2.log`, `openstack_abnormal.log` + `anomaly_labels.txt`) and BlueGene/L logs (`BGL.log`, where leading `-` denotes normal and any alert token denotes an alert) into a unified 8-column schema (`log_id`, `dataset`, `timestamp`, `service`, `level`, `is_error`, `label`, `raw_message`).
   - Aggregates logs into 5-minute health windows (`total_logs`, `error_count`, `error_rate`, `unique_services`, `true_anomaly_count`) and validates records against `UnifiedLogRow` and `MetricBucket`.

2. **Noise-Resistant Anomaly Detection (`p2_anomaly/detector.py`)**
   - **Causal Clean-Baseline Rolling Z-Score**: Computes causal rolling Z-scores (`ROLLING_WINDOW = 10`, `Z_THRESHOLD = 3.0`) on `error_rate` while excluding prior anomalous spikes (`error_rate > 0.01` or `z >= 3.0`) from the baseline so sustained outages do not mask themselves.
   - **Multivariate Isolation Forest**: Scales `[total_logs, error_count, error_rate, unique_services]` via `StandardScaler` and fits `IsolationForest(contamination="auto", random_state=42)` per dataset.
   - **Spike Suppression**: Requires `error_count > 0`, `z_score >= 3.0`, **and** `IsolationForest` outlier agreement—suppressing zero-error traffic bursts while attaching a calibrated `0–100` `severity_score`, `affected_services`, and up to 3 exact `raw_message` log snippets per anomaly.

3. **Trend Forecasting & Time-to-Failure Predictor (`p2_anomaly/predictor.py`)**
   - Analyzes the trailing 12 five-minute buckets (`TRAILING_BUCKETS = 12`) per dataset using `numpy.polyfit` linear slopes and Exponential Moving Averages (`EMA_SPAN = 4`) for both `error_rate` and `error_count`.
   - Produces a normalized `failure_probability` (`0.0–1.0`), canonical `risk_level` (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), `time_to_failure_minutes` (when error trajectories are climbing toward critical thresholds), and plain-English `drivers`.

---

## Deliverables & Module Status

| Module / Contract | Status | Artifact / File | Description |
| :--- | :--- | :--- | :--- |
| **Shared Contracts** | Implemented | [`shared/schemas.py`](shared/schemas.py) | Canonical paths & Pydantic v2 schemas (`UnifiedLogRow`, `MetricBucket`, `AnomalyRecord`, `DatasetPrediction`, `RCAGraph`, `AdvisorReport`) |
| **Data Ingestion** | Implemented | [`p1_data/ingest.py`](p1_data/ingest.py) | Multi-source log parser -> `unified_logs.csv` (`8.46 MB`) & `metrics_5min.csv` (`5.2 KB`) |
| **Anomaly Detector** | Implemented | [`p2_anomaly/detector.py`](p2_anomaly/detector.py) | Causal rolling Z-score + `IsolationForest` detector -> `anomalies.json` |
| **Failure Predictor** | Implemented | [`p2_anomaly/predictor.py`](p2_anomaly/predictor.py) | `numpy.polyfit` + EMA risk & Time-to-Failure forecaster -> `predictions.json` |
| **RCA Graph** | Implemented | [`p3_graph/correlator.py`](p3_graph/correlator.py) | Evidence-prioritized cross-service correlation & NetworkX root-cause graph -> `rca_graph.json` |
| **AI Incident Advisor** | Implemented | [`p4_agents/workflow.py`](p4_agents/workflow.py) | LangGraph four-agent synthesis, Gemini/Groq optional phrasing, grounded Q&A & deterministic fallback -> `advisor_report.json` |
| **Interactive Dashboard** | Implemented | [`p5_ui/app.py`](p5_ui/app.py) | Local Streamlit dashboard for upload, investigation, forecast, advisor and log Q&A |

---

## Empirical Results (Verified on Processed Datasets)

All metrics below are directly measured from [`data/processed/unified_logs.csv`](data/processed/unified_logs.csv), [`data/processed/metrics_5min.csv`](data/processed/metrics_5min.csv), [`data/processed/anomalies.json`](data/processed/anomalies.json), and [`data/processed/predictions.json`](data/processed/predictions.json):

| Metric | BGL (`bgl`) | OpenStack (`openstack`) |
| :--- | :---: | :---: |
| **Logs Analyzed** | `30,000` | `30,432` |
| **5-Minute Windows** | `77` | `49` |
| **Unique Services** | `4` | `11` |
| **Error Logs (`is_error = 1`)** | `2,424` | `46` |
| **Ground-Truth Alert/Anomaly Labels** | `2,247` | `112` |
| **Peak / Mean 5-Min Error Rate** | `100.00%` / `8.68%` | `3.32%` / `0.14%` |
| **IsolationForest Outliers Flagged** | `18` | `9` |
| **Zero-Error Traffic Spikes Suppressed** | `6` | `7` |
| **Confirmed Anomaly Windows (`anomalies.json`)** | `12` | `2` |
| **Severity Score Range (`0–100`)** | `19.94 – 99.01` | `55.86 – 55.92` |
| **Affected Services Identified** | `RAS.APP`, `RAS.KERNEL` | `oslo_service.periodic_task` |
| **Predicted Risk (`predictions.json`)** | `MEDIUM` (`0.3918` prob, slope `-0.062754`) | `LOW` (`0.0580` prob, slope `+0.000116`) |

> **Why `time_to_failure_minutes` is currently `null`**: Both datasets' trailing 12-bucket trajectories show either deceleration from earlier bursts (`bgl`: slope `-0.062754`) or stabilization (`openstack`: latest window returned to `0` errors), so `predictor.py` intentionally avoids projecting spurious failure countdowns unless an upward climb toward critical thresholds is active.

---

## Repository Structure

```text
logpulse-bosch/
├── shared/
│   ├── __init__.py
│   └── schemas.py                  # Single source of truth: paths & Pydantic v2 schemas
├── data/
│   ├── processed/                  # Tracked in Git so teammates have ready-to-use data
│   │   ├── unified_logs.csv        # 60,432 normalized log rows (8.46 MB)
│   │   ├── metrics_5min.csv        # 126 aggregated 5-minute health windows
│   │   ├── anomalies.json          # 14 confirmed anomaly windows with log evidence
│   │   └── predictions.json        # Per-dataset risk score, probability, slope & drivers
│   └── raw/                        # Gitignored local LogHub archives & raw logs
├── p1_data/
│   ├── __init__.py
│   └── ingest.py                   # OpenStack & BGL parser + 5-min feature aggregator
├── p2_anomaly/
│   ├── __init__.py
│   ├── detector.py                 # Causal Z-score + IsolationForest anomaly detector
│   └── predictor.py                # Polyfit + EMA failure risk & TTF predictor
├── p3_graph/
│   └── correlator.py                # Evidence-prioritized RCA and cascade correlation
├── p4_agents/
│   ├── workflow.py                  # Four-agent LangGraph incident advisor
│   ├── chat_agent.py                # Grounded natural-language log Q&A
│   └── validate.py                  # Advisor evidence validation checks
├── p5_ui/
│   ├── app.py                       # Local Streamlit application entry point
│   └── views/                       # Dashboard investigation and advisor pages
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart Guide

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/rajsekharrr/Bosch-hackathon.git
cd logpulse-bosch
pip install -r requirements.txt
```

### 2. Optional Environment Configuration (`.env`)

For upcoming LLM-powered advisor features in `p4_agents/`, create a `.env` file (gitignored) in the repository root:

```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

### 3. Run Implemented Pipeline Modules

Processed datasets are already committed in `data/processed/`. You can re-run the implemented detection and forecasting stages immediately:

```bash
python p2_anomaly/detector.py
python p2_anomaly/predictor.py
```

### 4. Run the Local Dashboard

The hackathon demo runs locally with Streamlit:

```bash
streamlit run p5_ui/app.py
```

Open `http://localhost:8501`, then use the dashboard's **Load Sample Multi-Service Log** action for the strongest end-to-end predictive incident demonstration.

### 5. Run Batch Analysis on Your Own Logs

Place `.log`, `.txt`, or `.csv` files in an input directory and run:

```bash
python scripts/run_pipeline.py --input ./input --output ./output
```

This writes normalized logs, anomaly evidence, predictions, RCA, and an advisor report for every supported input file.

If you also place the raw LogHub files (`OpenStack.tar.gz` / `BGL.zip`) extracted under `data/raw/openstack/` and `data/raw/bgl/`, you can regenerate the base CSVs from scratch:

```bash
python p1_data/ingest.py
```

### 6. Teammate Branch Workflow

Create a dedicated branch per module and import contracts directly from `shared/schemas.py`:

```bash
git checkout -b feat/<your-module>
```

```python
from shared.schemas import (
    UNIFIED_LOGS_PATH,
    METRICS_PATH,
    ANOMALIES_PATH,
    PREDICTIONS_PATH,
    RCA_GRAPH_PATH,
    ADVISOR_REPORT_PATH,
)
```

---

## Team Contributions (5-Member Parallel Architecture)

| Member | Role & Ownership | Module |
| :--- | :--- | :--- |
| **Shreshth Panda** | Tech Lead, Data Ingestion Pipeline, Shared Schemas & System Integration | [`p1_data/`](p1_data/), [`shared/`](shared/) |
| **Gaurav** | Multivariate Anomaly Detection & Time-to-Failure Forecasting | [`p2_anomaly/`](p2_anomaly/) |
| **Shivam** | Cross-Service Event Correlation & Root Cause Evidence Graph | [`p3_graph/`](p3_graph/) |
| **Adithi** | LangGraph Multi-Agent Orchestrator & Natural Language Log Advisor | [`p4_agents/`](p4_agents/) |
| **Ashwin** | Interactive Streamlit Dashboard & Visualizations | [`p5_ui/`](p5_ui/) |
| **Ashwin** | Interactive Streamlit Dashboard & Visualizations | [`p5_ui/`](p5_ui/) |
# Bosch-hackathon
