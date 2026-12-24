"""Central configuration, feature schemas, and operational constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RUNTIME_DATA_DIR = ROOT / "runtime_data"
MODELS_DIR = ROOT / "models"

AI4I_CSV_PATH = DATA_DIR / "ai4i2020.csv"
MODEL_PATH = MODELS_DIR / "drishti_model.pkl"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

MODEL_VERSION = "v6-calibrated-cv"

# Assumed baseline throughput: 60 units/hour = 480 units per 8-hour shift
PRODUCTION_RATE_UNITS_PER_HOUR = 60

# Product quality variant encoding from AI4I 2020 ("Type" column)
TYPE_ENCODING = {"L": 0, "M": 1, "H": 2}

# Overstrain Failure (OSF) threshold limits (wear * torque, min*Nm) per AI4I quality type
OSF_LIMITS = {0: 11000.0, 1: 12000.0, 2: 13000.0}

# Real AI4I 2020 input features (synthetic vibration is intentionally excluded from ML)
RAW_ML_FEATURES = [
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
    "type_code",
]

# Engineered physics-informed features aligned with AI4I failure mechanisms
ENGINEERED_FEATURES = [
    "temp_diff",          # Process - Air temperature (K); drives Heat Dissipation Failure (HDF)
    "power_w",            # Torque * angular velocity (W); drives Power Failure (PWF)
    "overstrain_index",   # Tool wear * torque (min*Nm); drives Overstrain Failure (OSF)
    "overstrain_ratio",   # overstrain_index / type-specific OSF limit (> 1.0 signals OSF)
]

FEATURES = RAW_ML_FEATURES + ENGINEERED_FEATURES

# Failure-mode columns available in AI4I 2020 for diagnostic analysis
FAILURE_MODE_COLS = ["twf", "hdf", "pwf", "osf", "rnf"]

# Six-factor operational risk weights (must sum to 1.0)
RISK_WEIGHTS = {
    "machine_risk": 0.30,
    "production_risk": 0.20,
    "quality_risk": 0.15,
    "material_risk": 0.15,
    "workforce_risk": 0.10,
    "maintenance_risk": 0.10,
}

# Single source of truth for risk band thresholds: [min_inclusive, max_exclusive)
RISK_BANDS = [
    (0, 25, "Low"),
    (25, 50, "Moderate"),
    (50, 75, "High"),
    (75, 101, "Critical"),
]

# Machine IDs in the simulated 10-machine factory floor
MACHINE_IDS = [f"M{i:02d}" for i in range(1, 11)]

# Minimum risk floor for capped illustrative intervention scenarios
RESCUE_RISK_FLOOR = 8.0

# Available demo scenarios
SCENARIOS = [
    "Combined disruption",
    "All risk categories (demo)",
    "Machine overheating",
    "Material shortage",
    "Quality deviation",
    "Workforce shortage",
    "Normal operation",
]
