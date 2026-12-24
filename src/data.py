"""Data loading, physics-informed feature engineering, and dataset fingerprinting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    AI4I_CSV_PATH,
    FAILURE_MODE_COLS,
    FEATURES,
    OSF_LIMITS,
    RAW_ML_FEATURES,
    TYPE_ENCODING,
)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute physics-informed features aligned with AI4I 2020 failure mechanisms.

    Used identically during training, scoring, and what-if simulation to prevent
    training/serving skew.
    """
    out = df.copy()
    if "type_code" not in out.columns:
        if "type" in out.columns:
            out["type_code"] = (
                out["type"]
                .astype(str)
                .str.strip()
                .str.upper()
                .map(TYPE_ENCODING)
                .fillna(1)
                .astype(int)
            )
        else:
            # Default to 'M' (medium quality variant) if omitted in custom inputs
            out["type_code"] = 1
    else:
        out["type_code"] = (
            pd.to_numeric(out["type_code"], errors="coerce")
            .fillna(1)
            .clip(0, 2)
            .astype(int)
        )

    out["temp_diff"] = out["process_temperature"] - out["air_temperature"]
    out["power_w"] = out["torque"] * out["rotational_speed"] * (2.0 * np.pi / 60.0)
    out["overstrain_index"] = out["tool_wear"] * out["torque"]
    osf_limit = out["type_code"].map(OSF_LIMITS).fillna(12000.0)
    out["overstrain_ratio"] = out["overstrain_index"] / osf_limit
    return out


def load_ai4i_data(csv_path: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Load and standardize the AI4I 2020 Predictive Maintenance dataset if present.

    Intentionally excludes synthetic vibration noise from the ML feature matrix.
    """
    path = Path(csv_path) if csv_path is not None else AI4I_CSV_PATH
    if not path.exists():
        return None

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(
        columns={
            "air temperature [k]": "air_temperature",
            "process temperature [k]": "process_temperature",
            "rotational speed [rpm]": "rotational_speed",
            "torque [nm]": "torque",
            "tool wear [min]": "tool_wear",
            "machine failure": "label",
        }
    )

    if "label" not in df.columns:
        raise ValueError("Missing required target column 'label' (Machine failure).")

    df = add_engineered_features(df)
    validate_raw_feature_columns(df)

    keep_cols = FEATURES + ["label"]
    for col in FAILURE_MODE_COLS:
        if col in df.columns:
            keep_cols.append(col)

    return df[keep_cols].copy()


def create_synthetic_training_data(
    n: int = 6000, seed: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    """Generate physics-inspired synthetic data as a fallback when AI4I CSV is missing."""
    rng = np.random.default_rng(seed)
    air = rng.normal(300.0, 2.2, n)
    # Process temperature typically ~10K above air temperature; narrow gaps mimic HDF
    delta = rng.normal(10.0, 1.3, n).clip(5.0, 14.0)
    process = air + delta
    rpm = rng.normal(1530.0, 180.0, n).clip(1100.0, 2800.0)
    torque = rng.normal(40.0, 10.0, n).clip(5.0, 80.0)
    wear = rng.uniform(0.0, 250.0, n)
    # Match AI4I 2020 Type distribution: 60% L, 30% M, 10% H
    type_code = rng.choice([0, 1, 2], size=n, p=[0.6, 0.3, 0.1])

    raw = pd.DataFrame(
        {
            "air_temperature": air,
            "process_temperature": process,
            "rotational_speed": rpm,
            "torque": torque,
            "tool_wear": wear,
            "type_code": type_code,
        }
    )
    X = add_engineered_features(raw)

    # Combine smooth thermal, power, and type-aware overstrain failure risk terms
    raw_score = (
        0.9 * (8.6 - X["temp_diff"]).clip(lower=0.0)
        + 0.002 * (1380.0 - X["rotational_speed"]).clip(lower=0.0)
        + 0.0012 * (X["power_w"] - 9000.0).clip(lower=0.0)
        + 0.0012 * (3500.0 - X["power_w"]).clip(lower=0.0)
        + 8.0 * (X["overstrain_ratio"] - 0.95).clip(lower=0.0)
        + 0.015 * (X["tool_wear"] - 200.0).clip(lower=0.0)
    )
    probability = 1.0 / (1.0 + np.exp(-(raw_score - 3.6)))
    y = pd.Series((rng.random(n) < probability).astype(int), name="label")
    return X[FEATURES], y


def get_dataset_fingerprint(
    ai4i_df: Optional[pd.DataFrame], csv_path: Optional[Path] = None
) -> str:
    """Return a stable SHA-256 prefix fingerprint for the active training dataset."""
    path = Path(csv_path) if csv_path is not None else AI4I_CSV_PATH
    if ai4i_df is not None and path.exists():
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(8192), b""):
                digest.update(chunk)
        return digest.hexdigest()[:16]
    return "synthetic-v6-6000-seed42"


def get_failure_mode_summary(ai4i_df: Optional[pd.DataFrame]) -> Optional[dict]:
    """Return failure-mode counts from AI4I 2020 when mode columns exist."""
    if ai4i_df is None:
        return None
    present = [col for col in FAILURE_MODE_COLS if col in ai4i_df.columns]
    if not present:
        return None
    label_map = {
        "twf": "Tool Wear Failure (TWF)",
        "hdf": "Heat Dissipation Failure (HDF)",
        "pwf": "Power Failure (PWF)",
        "osf": "Overstrain Failure (OSF)",
        "rnf": "Random Failure (RNF)",
    }
    return {label_map[col]: int(ai4i_df[col].sum()) for col in present}


def validate_raw_feature_columns(df: pd.DataFrame) -> None:
    """Ensure all required raw ML columns exist before feature engineering."""
    missing = [col for col in RAW_ML_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required ML input columns: {missing}")
