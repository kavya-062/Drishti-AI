"""Isolated unit test suite for Drishti AI core modules (no Streamlit import side effects)."""

from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import pytest

from src.config import (
    FEATURES,
    MODEL_VERSION,
    PRODUCTION_RATE_UNITS_PER_HOUR,
    RAW_ML_FEATURES,
    RISK_WEIGHTS,
)
from src.data import (
    add_engineered_features,
    create_synthetic_training_data,
    get_dataset_fingerprint,
    load_ai4i_data,
    validate_raw_feature_columns,
)
from src.model import (
    _tune_threshold_on_validation,
    compute_file_sha256,
    predict_physics_rule_baseline,
    resolve_cache_paths,
    train_or_load_model,
)
from src.risk_engine import detect_failure_modes, explain, recommend, risk_band, score_factory
from src.simulator import build_demo_history, build_factory, simulate_rescue
from src.storage import append_csv_record, read_csv_history


class DummyModel:
    """Deterministic stub returning 10% failure probability for every row."""

    def predict_proba(self, X):
        return np.array([[0.9, 0.1]] * len(X))


class IncreasingRiskDummyModel:
    """Stub whose predicted risk increases when torque drops (tests non-clipped negative savings)."""

    def predict_proba(self, X):
        probs = np.where(X["torque"].to_numpy() < 35.0, 0.9, 0.1)
        return np.column_stack([1.0 - probs, probs])


def test_feature_schema_excludes_synthetic_vibration():
    assert "vibration" not in FEATURES
    assert "vibration" not in RAW_ML_FEATURES
    assert set(["temp_diff", "power_w", "overstrain_index", "overstrain_ratio"]).issubset(FEATURES)


def test_risk_weights_sum_to_one():
    assert abs(sum(RISK_WEIGHTS.values()) - 1.0) < 1e-9


@pytest.mark.parametrize(
    "score,expected",
    [
        (-5, "Low"),
        (0, "Low"),
        (24.99, "Low"),
        (25, "Moderate"),
        (49.99, "Moderate"),
        (50, "High"),
        (74.99, "High"),
        (75, "Critical"),
        (100, "Critical"),
        (150, "Critical"),
    ],
)
def test_risk_band_boundaries(score, expected):
    assert risk_band(score) == expected


def test_add_engineered_features_physics():
    df = pd.DataFrame(
        {
            "air_temperature": [300.0],
            "process_temperature": [308.0],
            "rotational_speed": [1200.0],
            "torque": [50.0],
            "tool_wear": [220.0],
            "type": ["L"],
        }
    )
    out = add_engineered_features(df)
    assert out.loc[0, "type_code"] == 0
    assert out.loc[0, "temp_diff"] == pytest.approx(8.0)
    assert out.loc[0, "power_w"] == pytest.approx(50.0 * 1200.0 * (2 * np.pi / 60.0))
    assert out.loc[0, "overstrain_index"] == pytest.approx(11000.0)
    assert out.loc[0, "overstrain_ratio"] == pytest.approx(1.0)


def test_validate_raw_feature_columns_raises_on_missing():
    with pytest.raises(ValueError, match="Missing required ML input columns"):
        validate_raw_feature_columns(pd.DataFrame({"air_temperature": [300.0]}))


def test_load_ai4i_or_synthetic_fallback(tmp_path):
    missing_csv = tmp_path / "does_not_exist.csv"
    assert load_ai4i_data(csv_path=missing_csv) is None
    assert get_dataset_fingerprint(None, csv_path=missing_csv).startswith("synthetic-")

    real = load_ai4i_data()
    if real is not None:
        for col in FEATURES + ["label"]:
            assert col in real.columns
        assert "vibration" not in real.columns


def test_synthetic_training_data_shape_and_labels():
    X, y = create_synthetic_training_data(n=500, seed=7)
    assert list(X.columns) == FEATURES
    assert len(X) == 500
    assert len(y) == 500
    assert set(y.unique()).issubset({0, 1})


def test_build_factory_has_10_machines_and_validates_target():
    df = build_factory("Combined disruption", "M04", 250)
    assert len(df) == 10
    with pytest.raises(ValueError, match="Unknown target machine"):
        build_factory("Combined disruption", "M99", 250)


def test_score_factory_exact_math_and_planned_output():
    df = pd.DataFrame(
        {
            "machine_id": ["M01"],
            "type_code": [1],
            "air_temperature": [300.0],
            "process_temperature": [310.0],
            "rotational_speed": [1500.0],
            "torque": [40.0],
            "tool_wear": [50.0],
            "vibration": [2.5],
            "production_output": [200],
            "planned_output": [400],  # Intentional non-500 baseline
            "defect_rate": [8.0],
            "material_stock_pct": [30.0],
            "worker_availability_pct": [42.5],
            "maintenance_overdue": [1],
            "loss_per_unit": [100],
        }
    )
    scored = score_factory(df, DummyModel()).iloc[0]
    expected_risk = (
        0.30 * 10.0   # DummyModel prob 0.1 * 100
        + 0.20 * 50.0 # (400 - 200) / 400 * 100
        + 0.15 * 50.0 # (8 - 2) / 12 * 100
        + 0.15 * 50.0 # (60 - 30) / 60 * 100
        + 0.10 * 50.0 # (85 - 42.5) / 85 * 100
        + 0.10 * 60.0 # overdue * 60
    )
    assert scored["risk_score"] == pytest.approx(expected_risk)
    assert scored["status"] == risk_band(expected_risk)
    expected_delay = min(5.0, max(0.0, expected_risk / 20.0))
    expected_units = int(np.ceil(expected_delay * PRODUCTION_RATE_UNITS_PER_HOUR))
    assert scored["estimated_lost_units"] == expected_units
    assert scored["estimated_financial_impact"] == expected_units * 100


def test_zero_risk_has_zero_delay_and_loss():
    class ZeroModel:
        def predict_proba(self, X):
            return np.array([[1.0, 0.0]] * len(X))

    df = pd.DataFrame(
        {
            "machine_id": ["M01"],
            "type_code": [1],
            "air_temperature": [300.0],
            "process_temperature": [310.0],
            "rotational_speed": [1500.0],
            "torque": [40.0],
            "tool_wear": [20.0],
            "vibration": [2.0],
            "production_output": [500],
            "planned_output": [500],
            "defect_rate": [1.0],
            "material_stock_pct": [90.0],
            "worker_availability_pct": [100.0],
            "maintenance_overdue": [0],
            "loss_per_unit": [250],
        }
    )
    scored = score_factory(df, ZeroModel()).iloc[0]
    assert scored["risk_score"] == pytest.approx(0.0)
    assert scored["estimated_delay_hours"] == pytest.approx(0.0)
    assert scored["estimated_lost_units"] == 0
    assert scored["estimated_financial_impact"] == 0


def test_demo_scenario_risk_ordering():
    factory = build_factory("All risk categories (demo)", "M04", 250)
    scored = score_factory(factory, DummyModel())
    risk = dict(zip(scored["machine_id"], scored["risk_score"]))
    status = dict(zip(scored["machine_id"], scored["status"]))
    assert risk["M07"] > risk["M04"] > risk["M09"] > risk["M02"] > risk["M01"]
    assert status["M01"] == "Low"
    assert status["M02"] == "Moderate"
    assert status["M04"] == "High"
    assert status["M07"] in {"High", "Critical"}


def test_extreme_sensor_inputs_stay_bounded():
    factory = build_factory("Normal operation", "M04", 250)
    factory.loc[:, ["air_temperature", "process_temperature", "vibration", "tool_wear"]] = 999.0
    scored = score_factory(factory, DummyModel())
    assert scored["risk_score"].between(0, 100).all()
    assert scored["estimated_financial_impact"].ge(0).all()


def test_detect_failure_modes_and_explanations():
    factory = build_factory("Machine overheating", "M04", 250)
    row = factory[factory["machine_id"] == "M04"].iloc[0]
    hints = detect_failure_modes(row)
    assert any("HDF" in h for h in hints)
    assert any("TWF" in h for h in hints)
    assert "temperature" in explain(row) or "thermal dissipation" in explain(row)
    assert len(recommend(row)) >= 2

    healthy = build_factory("All risk categories (demo)", "M04", 250)
    m01 = healthy[healthy["machine_id"] == "M01"].iloc[0]
    assert detect_failure_modes(m01) == []
    assert "No major abnormal" in explain(m01)
    assert "Continue monitoring" in recommend(m01)[0]


def test_tool_wear_200_and_pwf_osf_consistency():
    base = build_factory("All risk categories (demo)", "M04", 250)
    row = base[base["machine_id"] == "M01"].iloc[0].copy()
    # Exact boundary: tool_wear == 200 triggers TWF across all three functions
    row["tool_wear"] = 200.0
    row["torque"] = 40.0
    row["rotational_speed"] = 1500.0
    row["overstrain_index"] = 8000.0
    row["power_w"] = 40.0 * 1500.0 * (2.0 * np.pi / 60.0)
    assert any("TWF" in h for h in detect_failure_modes(row))
    assert "TWF" in explain(row)
    assert any("cutting tool" in a for a in recommend(row))

    # PWF + OSF triggers hints, explanation, and recommendations (never "No major abnormal")
    pwf_osf = row.copy()
    pwf_osf["type_code"] = 0  # OSF limit = 11,000
    pwf_osf["torque"] = 75.0
    pwf_osf["rotational_speed"] = 1500.0
    pwf_osf["power_w"] = 75.0 * 1500.0 * (2.0 * np.pi / 60.0)  # > 9,000 W
    pwf_osf["overstrain_index"] = 200.0 * 75.0  # 15,000 > 11,000
    hints = detect_failure_modes(pwf_osf)
    assert any("PWF" in h for h in hints)
    assert any("OSF" in h for h in hints)
    exp = explain(pwf_osf)
    assert "PWF" in exp and "OSF" in exp
    assert "No major abnormal" not in exp
    recs = recommend(pwf_osf)
    assert any("power" in a.lower() for a in recs)
    assert any("overstrain" in a.lower() for a in recs)


def test_simulate_rescue_roi_and_pure_model_modes():
    factory = build_factory("All risk categories (demo)", "M07", 250)
    scored = score_factory(factory, DummyModel())
    row = scored[scored["machine_id"] == "M07"].iloc[0]

    capped = simulate_rescue(row, DummyModel(), use_assumed_cap=True)
    pure = simulate_rescue(row, DummyModel(), use_assumed_cap=False)

    assert len(capped) == 5
    assert capped.iloc[0]["Intervention cost (₹)"] == 0
    assert capped.iloc[0]["Estimated savings vs no action (₹)"] == 0
    assert (capped["Net benefit (₹)"] == capped["Estimated savings vs no action (₹)"] - capped["Intervention cost (₹)"]).all()
    assert (capped.iloc[1:]["Risk score"] >= 8.0).all()
    assert (capped.iloc[1:]["Risk score"] <= float(capped.iloc[0]["Risk score"])).all()
    assert (pure["Risk score"] == pure["Model-only risk"]).all()


def test_rescue_does_not_raise_very_low_risk_machine():
    factory = build_factory("All risk categories (demo)", "M04", 250)
    scored = score_factory(factory, DummyModel())
    row = scored[scored["machine_id"] == "M01"].iloc[0]
    rescue = simulate_rescue(row, DummyModel(), use_assumed_cap=True)
    base_risk = float(rescue.iloc[0]["Risk score"])
    assert (rescue.iloc[1:]["Risk score"] <= base_risk).all()
    # Best net benefit on a healthy machine should be "No action (baseline)"
    best = rescue.sort_values(["Net benefit (₹)", "Risk score"], ascending=[False, True]).iloc[0]
    assert best["Strategy"] == "No action (baseline)"


def test_rescue_pure_model_shows_negative_savings_when_risk_rises():
    factory = build_factory("All risk categories (demo)", "M04", 250)
    scored = score_factory(factory, IncreasingRiskDummyModel())
    row = scored[scored["machine_id"] == "M01"].iloc[0]
    pure = simulate_rescue(row, IncreasingRiskDummyModel(), use_assumed_cap=False)
    load_row = pure[pure["Strategy"] == "Reduce load + rebalance work"].iloc[0]
    assert load_row["Model-only risk"] > pure.iloc[0]["Risk score"]
    assert load_row["Estimated savings vs no action (₹)"] < 0


def test_maintenance_cap_does_not_erase_pure_material_shortage():
    factory = build_factory("Material shortage", "M04", 250)
    factory.loc[factory["machine_id"] == "M04", "maintenance_overdue"] = 0
    class ZeroModel:
        def predict_proba(self, X):
            return np.array([[1.0, 0.0]] * len(X))

    scored = score_factory(factory, ZeroModel())
    row = scored[scored["machine_id"] == "M04"].iloc[0]
    capped = simulate_rescue(row, ZeroModel(), use_assumed_cap=True)
    maint = capped[capped["Strategy"] == "Immediate maintenance"].iloc[0]
    assert maint["Risk score"] == pytest.approx(float(capped.iloc[0]["Risk score"]))


def test_rule_baseline_and_f2_threshold_tuning():
    X = add_engineered_features(
        pd.DataFrame(
            {
                "air_temperature": [300.0, 318.0, 300.0],
                "process_temperature": [310.0, 325.0, 310.0],
                "rotational_speed": [1500.0, 1280.0, 1500.0],
                "torque": [40.0, 50.0, 40.0],
                "tool_wear": [50.0, 220.0, 200.0],
                "type_code": [1, 0, 1],
            }
        )
    )
    preds = predict_physics_rule_baseline(X)
    assert list(preds) == [0, 1, 1]

    y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probs = np.array([0.1, 0.2, 0.25, 0.35, 0.32, 0.45, 0.6, 0.9])
    thr_f2, def_f2, best_f2, adopted_f2 = _tune_threshold_on_validation(y_val, probs, metric="F2")
    assert adopted_f2 is True
    assert thr_f2 < 0.50
    assert best_f2 > def_f2


def test_cache_paths_isolated_by_metric(tmp_path):
    m_f1, meta_f1 = resolve_cache_paths(tmp_path / "m.pkl", tmp_path / "meta.json", "F1")
    m_f2, meta_f2 = resolve_cache_paths(tmp_path / "m.pkl", tmp_path / "meta.json", "F2")
    m_pr, meta_pr = resolve_cache_paths(tmp_path / "m.pkl", tmp_path / "meta.json", "PR-AUC")
    assert len({m_f1, m_f2, m_pr}) == 3
    assert len({meta_f1, meta_f2, meta_pr}) == 3


def test_build_demo_history_is_stable_and_bounded():
    factory = build_factory("Normal operation", "M04", 250)
    scored = score_factory(factory, DummyModel())
    ref = pd.Timestamp("2026-12-01 12:00:00")
    h1 = build_demo_history(scored, scenario="Normal operation", periods=12, reference_time=ref)
    h2 = build_demo_history(scored, scenario="Normal operation", periods=12, reference_time=ref)
    assert len(h1) == 120
    assert h1.equals(h2)
    assert h1["risk_score"].between(0, 100).all()


def test_csv_storage_append_and_read(tmp_path):
    path = tmp_path / "incident_history.csv"
    assert read_csv_history(path).empty
    append_csv_record(path, {"selected_machine": "M04", "target_machine": "M04", "risk_score": 80})
    append_csv_record(path, {"selected_machine": "M01", "target_machine": "M04", "risk_score": 12})
    saved = read_csv_history(path, limit=10)
    assert len(saved) == 2
    assert list(saved["selected_machine"]) == ["M04", "M01"]
    assert list(saved["target_machine"]) == ["M04", "M04"]


def test_model_train_cache_hit_and_checksum_invalidation(tmp_path):
    model_path = tmp_path / "model.pkl"
    meta_path = tmp_path / "meta.json"
    missing_csv = tmp_path / "missing.csv"

    # First run trains on synthetic fallback and persists model + checksum metadata
    model1, metrics1 = train_or_load_model(
        model_path=model_path,
        metadata_path=meta_path,
        csv_path=missing_csv,
        selection_metric="F1",
    )
    assert model_path.exists()
    assert meta_path.exists()
    assert metrics1["loaded_from_cache"] is False
    assert len(metrics1["model_comparison"]) == 4
    assert "pr_auc" in metrics1 and "f2" in metrics1
    assert "rule_baseline_val" in metrics1 and "cv_summary" in metrics1
    assert "test_brier_score" in metrics1 and "active_confusion_matrix" in metrics1
    assert metrics1["feature_importance_scoring"] == "average_precision"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["version"] == MODEL_VERSION
    assert meta["model_sha256"] == compute_file_sha256(model_path)

    with open(model_path, "rb") as handle:
        payload = pickle.load(handle)
    assert payload["features"] == FEATURES
    assert payload["selected_model_name"] == metrics1["selected_model_name"]
    assert type(payload["model"]).__name__ == type(model1).__name__

    # Second run must hit the validated cache without retraining
    model2, metrics2 = train_or_load_model(
        model_path=model_path,
        metadata_path=meta_path,
        csv_path=missing_csv,
        selection_metric="F1",
    )
    assert metrics2["loaded_from_cache"] is True
    assert type(model2).__name__ == type(model1).__name__

    # Tampering with metadata checksum must trigger safe retraining
    meta["model_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    _, metrics3 = train_or_load_model(
        model_path=model_path,
        metadata_path=meta_path,
        csv_path=missing_csv,
        selection_metric="F1",
    )
    assert metrics3["loaded_from_cache"] is False
    assert "checksum mismatch" in metrics3["data_source"].lower()


def test_model_rejects_unknown_selection_metric(tmp_path):
    with pytest.raises(ValueError, match="Unsupported selection_metric"):
        train_or_load_model(
            model_path=tmp_path / "m.pkl",
            metadata_path=tmp_path / "m.json",
            csv_path=tmp_path / "missing.csv",
            selection_metric="INVALID",
        )
