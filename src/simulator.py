"""Factory scenario simulation, ROI-aware Rescue Simulator, and trend generation."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.config import (
    MACHINE_IDS,
    PRODUCTION_RATE_UNITS_PER_HOUR,
    RESCUE_RISK_FLOOR,
    RISK_WEIGHTS,
)
from src.data import add_engineered_features
from src.risk_engine import risk_band, score_factory

DERIVED_COLUMNS = [
    "temp_diff",
    "power_w",
    "overstrain_index",
    "overstrain_ratio",
    "machine_risk",
    "production_risk",
    "quality_risk",
    "material_risk",
    "workforce_risk",
    "maintenance_risk",
    "risk_score",
    "status",
    "estimated_delay_hours",
    "estimated_lost_units",
    "estimated_financial_impact",
]

# Illustrative intervention plans with disclosed costs (INR), target risk factors,
# and expected risk-reduction caps (bounded by the risk in those target factors).
RESCUE_PLANS: Dict[str, Dict[str, Any]] = {
    "Immediate maintenance": {
        "changes": {
            "air_temperature": 300.0,
            "process_temperature": 310.5,
            "rotational_speed": 1520.0,
            "torque": 38.0,
            "vibration": 3.0,
            "tool_wear": 0.0,
            "maintenance_overdue": 0,
        },
        "target_factors": ["machine_risk", "maintenance_risk"],
        "expected_reduction": 22.0,
        "intervention_cost_inr": 8000,
    },
    "Reduce load + rebalance work": {
        "changes": {
            "rotational_speed": 1480.0,
            "torque": 32.0,
        },
        "target_factors": ["machine_risk", "workforce_risk"],
        "expected_reduction": 15.0,
        "intervention_cost_inr": 3500,
    },
    "Expedite materials + quality check": {
        "changes": {},
        "target_factors": ["material_risk", "quality_risk"],
        "expected_reduction": 18.0,
        "intervention_cost_inr": 5000,
    },
    "Coordinated recovery plan": {
        "changes": {
            "air_temperature": 300.0,
            "process_temperature": 310.5,
            "rotational_speed": 1520.0,
            "torque": 35.0,
            "vibration": 3.0,
            "tool_wear": 0.0,
            "maintenance_overdue": 0,
        },
        "target_factors": list(RISK_WEIGHTS.keys()),
        "expected_reduction": 40.0,
        "intervention_cost_inr": 22000,
    },
}


def build_factory(
    scenario: str, target: str = "M04", loss_per_unit: int = 250
) -> pd.DataFrame:
    """Create a deterministic 10-machine simulated factory floor for a scenario."""
    rng = np.random.default_rng(12)
    n = len(MACHINE_IDS)
    air = rng.normal(300.0, 1.5, n)
    process = air + rng.normal(10.2, 0.6, n)

    df = pd.DataFrame(
        {
            "machine_id": MACHINE_IDS,
            "type_code": rng.choice([0, 1, 2], n, p=[0.5, 0.3, 0.2]),
            "air_temperature": air,
            "process_temperature": process,
            "rotational_speed": rng.normal(1520.0, 80.0, n),
            "torque": rng.normal(40.0, 6.0, n),
            "tool_wear": rng.uniform(35.0, 165.0, n),
            # Separate non-ML shop-floor indicator for operator context only
            "vibration": rng.normal(3.0, 0.45, n).clip(0.5, 10.0),
            "production_output": rng.integers(455, 515, n),
            "planned_output": 500,
            "defect_rate": rng.uniform(1.0, 3.8, n),
            "material_stock_pct": rng.uniform(60.0, 100.0, n),
            "worker_availability_pct": rng.uniform(86.0, 100.0, n),
            "maintenance_overdue": rng.choice([0, 1], n, p=[0.88, 0.12]),
            "loss_per_unit": int(loss_per_unit),
        }
    )

    matches = df.index[df["machine_id"] == target]
    if len(matches) == 0:
        raise ValueError(f"Unknown target machine '{target}'. Expected one of {MACHINE_IDS}.")
    idx = matches[0]

    if scenario == "Machine overheating":
        # Narrow temp_diff (7.0 K) + low RPM (1280) mirrors AI4I HDF + high wear
        df.loc[
            idx,
            ["air_temperature", "process_temperature", "rotational_speed", "torque", "vibration", "tool_wear"],
        ] = [318.0, 325.0, 1280.0, 52.0, 7.8, 225.0]
        df.loc[idx, ["production_output", "maintenance_overdue"]] = [365, 1]

    elif scenario == "Material shortage":
        df.loc[idx, ["material_stock_pct", "production_output"]] = [8.0, 390]

    elif scenario == "Quality deviation":
        df.loc[idx, ["defect_rate", "production_output"]] = [13.5, 405]

    elif scenario == "Workforce shortage":
        df.loc[idx, ["worker_availability_pct", "production_output"]] = [42.0, 380]

    elif scenario == "Combined disruption":
        df.loc[
            idx,
            ["air_temperature", "process_temperature", "rotational_speed", "torque", "vibration", "tool_wear"],
        ] = [316.0, 323.0, 1260.0, 58.0, 7.1, 220.0]
        df.loc[
            idx,
            [
                "production_output",
                "maintenance_overdue",
                "material_stock_pct",
                "defect_rate",
                "worker_availability_pct",
            ],
        ] = [340, 1, 18.0, 10.5, 58.0]

    elif scenario == "All risk categories (demo)":
        # Explicit nominal baseline for M01 guarantees Low band regardless of RNG
        df.loc[
            df["machine_id"] == "M01",
            [
                "type_code", "air_temperature", "process_temperature", "rotational_speed",
                "torque", "tool_wear", "vibration", "production_output",
                "defect_rate", "material_stock_pct", "worker_availability_pct", "maintenance_overdue",
            ],
        ] = [1, 298.5, 309.0, 1540.0, 38.0, 60.0, 2.5, 495, 1.5, 90.0, 96.0, 0]
        # Moderate band
        df.loc[
            df["machine_id"] == "M02",
            [
                "air_temperature", "process_temperature", "rotational_speed",
                "torque", "vibration", "tool_wear", "production_output",
                "defect_rate", "material_stock_pct", "worker_availability_pct", "maintenance_overdue",
            ],
        ] = [302.0, 311.5, 1460.0, 44.0, 4.8, 175.0, 395, 6.5, 28.0, 68.0, 1]
        # Elevated Moderate / High band
        df.loc[
            df["machine_id"] == "M09",
            [
                "air_temperature", "process_temperature", "rotational_speed",
                "torque", "vibration", "tool_wear", "production_output",
                "defect_rate", "material_stock_pct", "worker_availability_pct", "maintenance_overdue",
            ],
        ] = [312.0, 320.2, 1340.0, 50.0, 6.2, 205.0, 320, 9.5, 15.0, 50.0, 1]
        # High band
        df.loc[
            df["machine_id"] == "M04",
            [
                "type_code", "air_temperature", "process_temperature", "rotational_speed",
                "torque", "vibration", "tool_wear", "production_output",
                "defect_rate", "material_stock_pct", "worker_availability_pct", "maintenance_overdue",
            ],
        ] = [0, 316.0, 323.5, 1290.0, 59.0, 7.0, 225.0, 230, 13.0, 4.0, 30.0, 1]
        # Critical band
        df.loc[
            df["machine_id"] == "M07",
            [
                "type_code", "air_temperature", "process_temperature", "rotational_speed",
                "torque", "vibration", "tool_wear", "production_output",
                "defect_rate", "material_stock_pct", "worker_availability_pct", "maintenance_overdue",
            ],
        ] = [0, 320.0, 326.5, 1180.0, 72.0, 9.0, 248.0, 100, 20.0, 0.0, 10.0, 1]

    return add_engineered_features(df)


def _apply_plan_changes(
    baseline_row: pd.Series, base_scored: pd.Series, plan_name: str
) -> pd.DataFrame:
    """Apply scenario-appropriate intervention adjustments to a single machine row."""
    candidate = pd.DataFrame([baseline_row.copy()])
    idx = candidate.index[0]

    for field, value in RESCUE_PLANS[plan_name]["changes"].items():
        candidate.loc[idx, field] = value

    cur_out = int(baseline_row["production_output"])
    cur_vib = float(baseline_row.get("vibration", 3.0))
    cur_mat = float(baseline_row["material_stock_pct"])
    cur_def = float(baseline_row["defect_rate"])
    cur_wrk = float(baseline_row["worker_availability_pct"])

    if plan_name == "Immediate maintenance":
        # Recover output only when machine/maintenance stress was elevated
        if float(base_scored["machine_risk"]) >= 25.0 or bool(baseline_row["maintenance_overdue"]):
            candidate.loc[idx, "production_output"] = max(cur_out, 470)
    elif plan_name == "Reduce load + rebalance work":
        candidate.loc[idx, "vibration"] = max(2.8, cur_vib - 1.8)
        candidate.loc[idx, "worker_availability_pct"] = max(cur_wrk, 88.0)
        if float(base_scored["workforce_risk"]) > 0.0 or float(base_scored["machine_risk"]) >= 25.0:
            candidate.loc[idx, "production_output"] = max(cur_out, 455)
    elif plan_name == "Expedite materials + quality check":
        candidate.loc[idx, "material_stock_pct"] = max(cur_mat, 75.0)
        candidate.loc[idx, "defect_rate"] = min(cur_def, 3.0)
        if float(base_scored["material_risk"]) > 0.0 or float(base_scored["quality_risk"]) > 0.0:
            candidate.loc[idx, "production_output"] = max(cur_out, 475)
    elif plan_name == "Coordinated recovery plan":
        candidate.loc[idx, "production_output"] = max(cur_out, 485)
        candidate.loc[idx, "defect_rate"] = min(cur_def, 2.5)
        candidate.loc[idx, "material_stock_pct"] = max(cur_mat, 85.0)
        candidate.loc[idx, "worker_availability_pct"] = max(cur_wrk, 95.0)

    return candidate


def simulate_rescue(
    row: pd.Series, model: Any, use_assumed_cap: bool = True
) -> pd.DataFrame:
    """Compare baseline + 4 rescue plans with pure ML risk, capped risk, cost, and ROI."""
    raw_row = row.drop(labels=[c for c in DERIVED_COLUMNS if c in row.index])
    baseline = pd.DataFrame([raw_row])
    base_scored = score_factory(baseline, model).iloc[0]
    base_risk = float(base_scored["risk_score"])
    loss_per_unit = int(row["loss_per_unit"])
    floor = min(base_risk, RESCUE_RISK_FLOOR)

    def build_record(
        strategy: str,
        active_risk: float,
        model_only_risk: float,
        intervention_cost: int,
    ) -> Dict[str, Any]:
        delay_hours = float(np.clip(active_risk / 20.0, 0.0, 5.0))
        lost_units = int(np.ceil(delay_hours * PRODUCTION_RATE_UNITS_PER_HOUR))
        est_loss = lost_units * loss_per_unit
        return {
            "Strategy": strategy,
            "Risk score": round(float(active_risk), 1),
            "Model-only risk": round(float(model_only_risk), 1),
            "Estimated delay (hrs)": round(delay_hours, 2),
            "Estimated units at risk": lost_units,
            "Estimated loss (₹)": est_loss,
            "Intervention cost (₹)": int(intervention_cost),
        }

    records = [build_record("No action (baseline)", base_risk, base_risk, 0)]

    for plan_name, plan_cfg in RESCUE_PLANS.items():
        candidate = _apply_plan_changes(raw_row, base_scored, plan_name)
        model_only_risk = float(score_factory(candidate, model).iloc[0]["risk_score"])
        if use_assumed_cap:
            # Bound illustrative cap by the baseline risk present in factors this plan targets
            applicable_budget = sum(
                RISK_WEIGHTS[factor] * float(base_scored[factor])
                for factor in plan_cfg["target_factors"]
            )
            effective_reduction = min(float(plan_cfg["expected_reduction"]), applicable_budget)
            target_cap = max(floor, base_risk - effective_reduction)
            active_risk = max(floor, min(model_only_risk, target_cap))
        else:
            active_risk = model_only_risk

        records.append(
            build_record(
                plan_name,
                active_risk,
                model_only_risk,
                int(plan_cfg["intervention_cost_inr"]),
            )
        )

    comparison = pd.DataFrame(records)
    baseline_loss = int(comparison.iloc[0]["Estimated loss (₹)"])
    # Do not clip negative savings: transparently show if a pure-model change increases risk
    comparison["Estimated savings vs no action (₹)"] = (
        baseline_loss - comparison["Estimated loss (₹)"]
    ).astype(int)
    comparison["Net benefit (₹)"] = (
        comparison["Estimated savings vs no action (₹)"]
        - comparison["Intervention cost (₹)"]
    ).astype(int)
    comparison["ROI (%)"] = np.where(
        comparison["Intervention cost (₹)"] > 0,
        (
            comparison["Net benefit (₹)"]
            / comparison["Intervention cost (₹)"]
            * 100.0
        ).round(1),
        0.0,
    )
    return comparison


def build_demo_history(
    scored: pd.DataFrame,
    scenario: str = "Normal operation",
    periods: int = 12,
    reference_time: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Create stable, scenario-aware synthetic snapshots for trend visualisation."""
    rng = np.random.default_rng(2026)
    end_ts = (
        pd.Timestamp(reference_time)
        if reference_time is not None
        else pd.Timestamp.now().floor("h")
    )
    timestamps = pd.date_range(end=end_ts, periods=periods, freq="h")
    is_normal = scenario == "Normal operation"
    rows = []

    for _, machine in scored.iterrows():
        current = float(machine["risk_score"])
        # Flat noise in normal operation; gentle build-up toward current score in disruptions
        drift_slope = 0.0 if is_normal else min(1.8, max(0.25, current / 40.0))
        for step, timestamp in enumerate(timestamps):
            if step == periods - 1:
                value = current
            else:
                drift = (step - (periods - 1)) * drift_slope
                noise = float(rng.normal(0.0, 0.9))
                value = float(np.clip(current + drift + noise, 0.0, 100.0))
            rows.append(
                {
                    "timestamp": timestamp,
                    "machine_id": machine["machine_id"],
                    "risk_score": round(value, 2),
                    "status": risk_band(value),
                }
            )
    return pd.DataFrame(rows)
