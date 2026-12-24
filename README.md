# DRISHTI AI — Industrial Disruption Early-Warning & Decision-Support

A modular, portfolio-grade Streamlit application combining **physics-informed predictive maintenance ML** with a **six-factor operational risk engine** and an **ROI-aware production rescue simulator**.

## Problem
Unplanned production disruptions cause downtime, defects, material stockouts, and financial loss. Drishti AI demonstrates how machine-level sensor physics and plant operational context can be combined to prioritize attention, explain likely failure mechanisms, and compare response plans by **net economic benefit** (loss avoided minus intervention cost) as well as risk reduction.

## Demo

### Factory Floor Risk Monitor
![Factory floor risk monitor](docs/images/dashboard.png)

### ROI-Aware Rescue Simulator
![ROI-aware rescue simulator](docs/images/rescue-simulator.png)

### Technical Details
![Technical details metrics](docs/images/technical-metrics.png)
## Key Capabilities
- **10-machine factory floor monitor** with color-coded risk bands (`Low` / `Moderate` / `High` / `Critical`).
- **Physics-informed ML pipeline (`v6-calibrated-cv`)** trained on the AI4I 2020 benchmark dataset (10,000 milling records), comparing **4 candidate models** (including `HistGradientBoosting` with and without `class_weight="balanced"`, `Random Forest`, and `Logistic Regression`) alongside a **deterministic physics rule baseline (`HDF/PWF/OSF/TWF`)**, with **5-fold Stratified CV** and **Brier-score calibration gating**.
- **Clean feature discipline**: synthetic shop-floor `vibration` is intentionally **excluded** from ML training and displayed only as an illustrative operator signal; `overstrain_ratio` normalizes `wear × torque` by the type-specific AI4I OSF limit (`11k / 12k / 13k`).
- **Consistent failure-mode diagnostics** highlighting AI4I signatures (`HDF`, `PWF`, `OSF`, `TWF ≥ 200 min`) uniformly across pills, explanations, and operator recommendations.
- **Six-factor operational risk engine** blending ML failure probability (30%), production shortfall (20%), quality defects (15%), material stock (15%), workforce availability (10%), and overdue maintenance (10%), with **zero-risk → zero-delay** financial exposure math.
- **ROI-aware What-if Rescue Simulator** comparing baseline (`No action`) plus 4 interventions with:
  - Toggle between **target-factor-bounded illustrative cap** vs **pure ML recalculation**
  - Explicit **intervention cost**, **loss avoided** (unclipped so regressions show transparently), **net benefit**, and **ROI (%)**
  - Allows **No action (baseline)** to win when every intervention has negative net benefit
- **Atomic, SHA-256 verified model cache** namespaced by selection metric (`F1`, `F2`, `PR-AUC`) so switching metrics never clobbers the `F1` cache.
- **Persistent CSV audit trail** (`runtime_data/incident_history.csv` and `runtime_data/human_feedback.csv`) logging both `selected_machine` and `target_machine`, viewable directly in the dashboard.
- **Modular `src/` package** with zero Streamlit import side effects and an isolated `pytest` suite (`tmp_path`-based, no disk mutation during tests).

## Architecture
```text
AI4I 2020 CSV (or physics fallback)
        │
        ▼
src/data.py         → Physics features (temp_diff, power_w, overstrain_index, overstrain_ratio, type_code)
        │
        ▼
src/model.py        → 4-model stratified 60/20/20 split + 5-fold CV, Brier calibration check,
                      validation-only selection & threshold tuning
        │              + SHA-256 verified model/metadata cache
        ▼
src/risk_engine.py  → Six-factor score + single-source risk bands + HDF/PWF/OSF/TWF hints
        │
        ▼
src/simulator.py    → Scenario floor + ROI-aware Rescue Simulator (pure model vs capped toggle)
        │
        ▼
app.py              → Thin Streamlit Command Center + CSV export & audit trail viewer (src/storage.py)
```

## Project Structure
```text
Drishti-AI/
├── app.py                     # Thin Streamlit UI layer
├── src/
│   ├── __init__.py
│   ├── config.py              # Central constants, schemas, risk weights & band thresholds
│   ├── data.py                # AI4I loader, physics feature engineering, synthetic fallback
│   ├── model.py               # Training, validation selection, threshold tuning, SHA-256 cache
│   ├── risk_engine.py         # Six-factor risk engine, failure-mode hints, explanations
│   ├── simulator.py           # Factory floor scenarios, ROI rescue simulator, demo trend
│   └── storage.py             # CSV append & history read helpers
├── tests/
│   └── test_app.py            # Isolated unit tests (no Streamlit import side effects)
├── data/                      # Place ai4i2020.csv here (falls back to synthetic physics data)
├── models/                    # Auto-generated drishti_model.pkl + model_metadata.json
├── runtime_data/              # Persisted incident_history.csv & human_feedback.csv
├── .github/workflows/tests.yml
├── .dockerignore
├── .gitignore
├── Dockerfile
├── pytest.ini
├── requirements.txt
└── README.md
```

## How to Run
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

On first run after upgrading to `v6-calibrated-cv`, the app automatically detects the schema/version change, retrains on `data/ai4i2020.csv` (or the synthetic physics fallback if the CSV is absent), and saves both `models/drishti_model.pkl` and `models/model_metadata.json` with a SHA-256 checksum via atomic temp-file writes.

## How to Test
```bash
python -m pytest -q
# 33 passed
```

Tests run strictly against `src/` using `tmp_path` isolation and `DummyModel`, so they **do not** import Streamlit UI code or overwrite `models/drishti_model.pkl`. Coverage includes:
- Feature schema excluding synthetic `vibration` and including physics features
- Risk weight sum (`1.0`) and `risk_band()` boundary values
- Exact six-factor scoring math using dynamic `planned_output`
- Demo scenario risk ordering (`M07 > M04 > M09 > M02 > M01`) and extreme-input bounds
- Physics failure-mode hints (`HDF`, `TWF`), explanations, and recommendations
- ROI-aware rescue simulator (net benefit, pure model vs capped mode, low-risk non-increase)
- Deterministic demo history snapshots and CSV audit-trail storage
- Model cache hit behavior, SHA-256 checksum mismatch invalidation, and metric validation

## Run with Docker
```bash
docker build -t drishti-ai .
docker run -p 8501:8501 drishti-ai
```

Then open `http://localhost:8501`. The Docker image excludes host `.pkl` artifacts via `.dockerignore` and builds a container-matched model during `docker build` (using `data/ai4i2020.csv` if present, otherwise the synthetic physics fallback).

## ML Evaluation Methodology & Verified Results (`v6-calibrated-cv`)
- **Split:** Stratified 60% train (6,000) / 20% validation (2,000) / 20% untouched test set (2,000; 68 failures, 3.39% positive rate).
- **Candidates:** `HistGradientBoosting`, `HistGradientBoosting (balanced)`, `Random Forest (balanced)`, and `Logistic Regression (balanced)`, compared alongside a **deterministic physics rule baseline** (`HDF | PWF | OSF | TWF ≥ 200`).
- **Selection:** Strictly on validation set (`F1` default, user-selectable `F2` or `PR-AUC` in sidebar), with **5-fold Stratified CV** reported on `train+val` only.
- **Calibration check:** Compares uncalibrated vs 5-fold sigmoid `CalibratedClassifierCV` strictly by validation **Brier score** (`0.00879` raw vs `0.00945` calibrated → retained raw; test Brier **`0.00692`**).
- **Threshold tuning:** Chosen strictly on validation data using the active metric (`F2` when `F2` is selected, otherwise `F1`) on a `0.05–0.95` grid (step `0.01`); adopted only if it beats `0.50` on validation.
- **Explainability:** Permutation feature importance computed on the validation split using **`scoring="average_precision"`** (PR-AUC, imbalance-aware).

### Validation-Set Model Comparison (AI4I 2020)
| Model | Type | Precision | Recall | F1 | F2 | PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| **HistGradientBoosting (balanced)** *(selected)* | ML candidate | **0.902** | **0.809** | **0.853** | **0.826** | **0.871** |
| HistGradientBoosting | ML candidate | 0.902 | 0.676 | 0.773 | 0.712 | 0.860 |
| Random Forest (balanced) | ML candidate | 0.671 | 0.809 | 0.733 | 0.777 | 0.867 |
| Logistic Regression (balanced) | ML candidate | 0.154 | 0.824 | 0.260 | 0.441 | 0.436 |
| Physics Rule Baseline (`HDF/PWF/OSF/TWF`) | Rule baseline | 0.321 | 0.985 | 0.484 | 0.696 | — |

### 5-Fold Stratified CV Summary (`train+val` only; test untouched)
| Model | CV F1 (mean ± std) | CV F2 (mean) | CV PR-AUC (mean ± std) |
|---|---:|---:|---:|
| **HistGradientBoosting (balanced)** | **0.885 ± 0.011** | **0.846** | **0.897 ± 0.013** |
| HistGradientBoosting | 0.851 ± 0.024 | 0.806 | 0.884 ± 0.031 |
| Random Forest (balanced) | 0.739 ± 0.025 | 0.805 | 0.899 ± 0.019 |
| Logistic Regression (balanced) | 0.270 ± 0.010 | 0.454 | 0.462 ± 0.040 |

### Untouched Test-Set Results (`HistGradientBoosting (balanced)` vs Rule Baseline)
| Setting | Precision | Recall | F1 | F2 | PR-AUC | Confusion Matrix (TN / FP / FN / TP) |
|---|---:|---:|---:|---:|---:|---|
| Default threshold (`0.50`) | 0.919 | 0.838 | 0.877 | 0.853 | 0.895 | 1,927 / 5 / 11 / 57 |
| **Validation-tuned threshold (`0.62`, adopted)** | **0.950** | **0.838** | **0.891** | **0.858** | **0.895** | **1,929 / 3 / 11 / 57** |
| Physics Rule Baseline (`HDF/PWF/OSF/TWF`) | 0.307 | 0.971 | 0.466 | 0.678 | — | — |

*(Why ML beats pure physics rules here: rules achieve 0.971 recall but produce heavy false alarms from `TWF ≥ 200`, cutting precision to `0.307`. Active-threshold accuracy is `0.993`.)*

### Impact of Normalized Physics Feature (`v5` → `v6`)
Adding `overstrain_ratio = overstrain_index / osf_limit[type_code]` and switching permutation importance to `average_precision`:
- **Validation F1 (`HistGradientBoosting (balanced)`):** `0.815` → **`0.853`** (`+0.038`)
- **Validation PR-AUC:** `0.865` → **`0.871`** (`+0.006`)
- Top validation PR-AUC permutation importances: `rotational_speed` (`0.287`), `power_w` (`0.236`), `temp_diff` (`0.223`), `overstrain_ratio` (`0.207`), `tool_wear` (`0.070`), `torque` (`0.015`).

Full serialized metrics live in `models/model_metadata.json` and the **Technical Details** expander in the UI.

## Limitations & Disclosures
- Trained on the AI4I 2020 milling benchmark (not live plant telemetry).
- Synthetic `vibration` is excluded from ML training and shown only as an illustrative operator indicator.
- Factory floor values, delay assumptions (`60 units/hour`), intervention costs, and risk-reduction caps are illustrative business assumptions, not measured plant outcomes.
- No live IoT ingestion, authentication, role-based access, or production database is connected yet.

## Roadmap
- Live IoT sensor ingestion and time-ordered drift monitoring
- Multi-label ML classifier predicting `TWF` / `HDF` / `PWF` / `OSF` directly
- SQLite / Postgres audit store replacing local CSV logs
- Authentication, RBAC, and scheduled retraining pipeline
