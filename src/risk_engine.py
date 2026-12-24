"""Six-factor operational risk engine, risk bands, physics hints, and explanations."""

from __future__ import annotations

from typing import Any, List

import numpy as np
import pandas as pd

from src.config import (
    FEATURES,
    OSF_LIMITS,
    PRODUCTION_RATE_UNITS_PER_HOUR,
    RISK_BANDS,
    RISK_WEIGHTS,
)
from src.data import add_engineered_features


def risk_band(score: float) -> str:
    """Map a 0-100 operational risk score to its risk band using RISK_BANDS."""
    value = float(np.clip(score, 0.0, 100.0))
    for low, high, label in RISK_BANDS:
        if low <= value < high:
            return label
    return RISK_BANDS[-1][2]


def score_factory(df: pd.DataFrame, model: Any) -> pd.DataFrame:
    """Compute ML failure probability, six operational risk factors, and financial exposure."""
    out = add_engineered_features(df)
    machine_prob = np.asarray(model.predict_proba(out[FEATURES])[:, 1], dtype=float) * 100.0

    planned = out["planned_output"].clip(lower=1)
    out["machine_risk"] = np.clip(machine_prob, 0.0, 100.0)
    out["production_risk"] = ((planned - out["production_output"]).clip(lower=0) / planned * 100.0).clip(0.0, 100.0)
    out["quality_risk"] = ((out["defect_rate"] - 2.0).clip(lower=0) / 12.0 * 100.0).clip(0.0, 100.0)
    out["material_risk"] = ((60.0 - out["material_stock_pct"]).clip(lower=0) / 60.0 * 100.0).clip(0.0, 100.0)
    out["workforce_risk"] = ((85.0 - out["worker_availability_pct"]).clip(lower=0) / 85.0 * 100.0).clip(0.0, 100.0)
    out["maintenance_risk"] = (out["maintenance_overdue"].clip(0, 1) * 60.0).clip(0.0, 100.0)

    out["risk_score"] = sum(
        weight * out[col] for col, weight in RISK_WEIGHTS.items()
    ).clip(0.0, 100.0)

    band_edges = [-1] + [high for _, high, _ in RISK_BANDS]
    band_labels = [label for _, _, label in RISK_BANDS]
    out["status"] = pd.cut(
        out["risk_score"],
        bins=band_edges,
        right=False,
        labels=band_labels,
    ).astype(str)

    out["estimated_delay_hours"] = (out["risk_score"] / 20.0).clip(0.0, 5.0)
    out["estimated_lost_units"] = np.ceil(
        out["estimated_delay_hours"] * PRODUCTION_RATE_UNITS_PER_HOUR
    ).astype(int)
    out["estimated_financial_impact"] = (
        out["estimated_lost_units"] * out["loss_per_unit"].astype(int)
    )
    return out


def _compute_physics_flags(row: pd.Series) -> dict:
    """Return numeric physics quantities and boolean AI4I failure-mode triggers."""
    temp_diff = float(
        row.get("temp_diff", float(row["process_temperature"]) - float(row["air_temperature"]))
    )
    rpm = float(row["rotational_speed"])
    torque = float(row["torque"])
    wear = float(row["tool_wear"])
    power_w = float(row.get("power_w", torque * rpm * (2.0 * np.pi / 60.0)))
    overstrain = float(row.get("overstrain_index", wear * torque))
    type_code = int(row.get("type_code", 1))
    osf_limit = OSF_LIMITS.get(type_code, 12000.0)
    return {
        "temp_diff": temp_diff,
        "rpm": rpm,
        "torque": torque,
        "wear": wear,
        "power_w": power_w,
        "overstrain": overstrain,
        "osf_limit": osf_limit,
        "hdf": temp_diff < 8.6 and rpm < 1380.0,
        "pwf": power_w < 3500.0 or power_w > 9000.0,
        "osf": overstrain > osf_limit,
        "twf": wear >= 200.0,
    }


def detect_failure_modes(row: pd.Series) -> List[str]:
    """Identify physics-aligned AI4I failure-mode hints from current sensor values.

    These are rule-based diagnostic indicators complementing the binary ML probability.
    """
    hints: List[str] = []
    p = _compute_physics_flags(row)

    if p["hdf"]:
        hints.append(
            f"Heat Dissipation Failure (HDF) signature: ΔT = {p['temp_diff']:.1f} K (< 8.6 K) "
            f"at {p['rpm']:.0f} rpm (< 1380)"
        )
    if p["pwf"]:
        hints.append(
            f"Power Failure (PWF) signature: {p['power_w']:,.0f} W outside normal 3,500–9,000 W band"
        )
    if p["osf"]:
        hints.append(
            f"Overstrain Failure (OSF) signature: wear × torque = {p['overstrain']:,.0f} "
            f"(> {p['osf_limit']:,.0f})"
        )
    if p["twf"]:
        hints.append(f"Tool Wear Failure (TWF) watch: tool wear at {p['wear']:.0f} min (≥ 200 min)")
    return hints


def explain(row: pd.Series) -> str:
    """Build a human-readable explanation of why a machine carries elevated risk."""
    reasons: List[str] = []
    p = _compute_physics_flags(row)

    if float(row["air_temperature"]) > 310 or float(row["process_temperature"]) > 320:
        reasons.append("operating temperature is above the normal range")
    if p["hdf"]:
        reasons.append("thermal dissipation gap (ΔT) is narrow at low RPM (HDF signature)")
    if p["pwf"]:
        reasons.append(f"cutting power ({p['power_w']:,.0f} W) is outside 3,500–9,000 W (PWF signature)")
    if p["osf"]:
        reasons.append(
            f"overstrain index ({p['overstrain']:,.0f}) exceeds the {p['osf_limit']:,.0f} limit (OSF signature)"
        )
    if float(row.get("vibration", 0.0)) > 5.0:
        reasons.append("simulated vibration indicator is elevated (non-ML shop-floor signal)")
    if p["twf"]:
        reasons.append("tool wear is at or above the 200 min watch threshold (TWF watch)")
    if float(row["production_output"]) < 0.86 * float(row.get("planned_output", 500)):
        reasons.append("production output is below plan")
    if float(row["defect_rate"]) > 8.0:
        reasons.append("product defect rate is elevated")
    if float(row["material_stock_pct"]) < 25.0:
        reasons.append("material stock is critically low")
    if float(row["worker_availability_pct"]) < 65.0:
        reasons.append("worker availability is low")
    if bool(row["maintenance_overdue"]):
        reasons.append("preventive maintenance is overdue")

    if not reasons:
        return "No major abnormal signal detected in the current synthetic snapshot."
    return "Potential disruption because " + ", ".join(reasons) + "."


def recommend(row: pd.Series) -> List[str]:
    """Return prioritized, actionable operator recommendations for a machine snapshot."""
    actions: List[str] = []
    p = _compute_physics_flags(row)

    if (
        float(row["air_temperature"]) > 310
        or float(row["process_temperature"]) > 320
        or p["hdf"]
    ):
        actions.append("Inspect the cooling system, airflow, and temperature sensors.")
    if p["pwf"]:
        actions.append("Check spindle power draw, drive voltage, and speed/torque setpoints.")
    if p["osf"]:
        actions.append("Reduce cutting torque or feed load and inspect the tool for overstrain.")
    if float(row.get("vibration", 0.0)) > 5.0:
        actions.append("Inspect bearings, alignment, and machine mounting.")
    if p["twf"]:
        actions.append("Inspect or replace the worn cutting tool.")
    if bool(row["maintenance_overdue"]):
        actions.append("Escalate the overdue preventive maintenance work order.")
    if float(row["material_stock_pct"]) < 25.0:
        actions.append("Expedite material replenishment and verify alternate stock.")
    if float(row["defect_rate"]) > 8.0:
        actions.append("Hold a sample batch and run an immediate quality inspection.")
    if float(row["worker_availability_pct"]) < 65.0:
        actions.append("Reassign cross-trained operators or rebalance the shift plan.")
    if float(row["production_output"]) < 0.86 * float(row.get("planned_output", 500)):
        actions.append("Review the schedule and shift load to a healthy backup machine.")

    if not actions:
        actions.append("Continue monitoring and follow the normal preventive-maintenance schedule.")
    return actions
