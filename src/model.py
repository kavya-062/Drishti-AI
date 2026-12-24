"""Model training, validation-only selection, calibration, CV, and safe persistence."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURES,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    RAW_ML_FEATURES,
)
from src.data import (
    create_synthetic_training_data,
    get_dataset_fingerprint,
    get_failure_mode_summary,
    load_ai4i_data,
)

SELECTION_METRIC_KEYS = {"F1", "F2", "PR-AUC"}


def compute_file_sha256(path: Path) -> str:
    """Compute full SHA-256 hex digest for artifact integrity verification."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_cache_paths(
    model_path: Path, metadata_path: Path, selection_metric: str
) -> Tuple[Path, Path]:
    """Namespace cache artifacts by selection metric so switching metrics never clobbers F1."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    if selection_metric == "F1":
        return model_path, metadata_path
    slug = selection_metric.lower().replace("-", "_")
    return (
        model_path.with_name(f"{model_path.stem}_{slug}{model_path.suffix}"),
        metadata_path.with_name(f"{metadata_path.stem}_{slug}{metadata_path.suffix}"),
    )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def build_candidate_models() -> Dict[str, Any]:
    """Return candidate classifiers compared strictly on the validation split."""
    return {
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=42),
        "HistGradientBoosting (balanced)": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=42
        ),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=120,
            max_depth=9,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
        "Logistic Regression (balanced)": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        ),
    }


def predict_physics_rule_baseline(X: pd.DataFrame) -> np.ndarray:
    """Predict binary failure from deterministic AI4I physics signatures (HDF/PWF/OSF/TWF)."""
    hdf = (X["temp_diff"] < 8.6) & (X["rotational_speed"] < 1380.0)
    pwf = (X["power_w"] < 3500.0) | (X["power_w"] > 9000.0)
    if "overstrain_ratio" in X.columns:
        osf = X["overstrain_ratio"] > 1.0
    else:
        osf_limit = X["type_code"].map({0: 11000.0, 1: 12000.0, 2: 13000.0}).fillna(12000.0)
        osf = X["overstrain_index"] > osf_limit
    twf = X["tool_wear"] >= 200.0
    return (hdf | pwf | osf | twf).astype(int).to_numpy()


def _score_binary_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    pr_auc: Optional[float] = None
    if y_proba is not None:
        pr_auc = round(float(average_precision_score(y_true, y_proba)), 3)
    return {
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
        "F2": round(float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)), 3),
        "PR-AUC": pr_auc,
    }


def _try_load_cached_model(
    model_path: Path,
    metadata_path: Path,
    dataset_fingerprint: str,
    selection_metric: str,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]], str]:
    """Load cached model & metrics if checksum, schema, version, and fingerprint match.

    Skips retraining all candidate models on valid cache hits.
    """
    if not (model_path.exists() and metadata_path.exists()):
        return None, None, ""

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("version") != MODEL_VERSION:
            return None, None, "Saved model version mismatch; retraining"
        if metadata.get("features") != FEATURES:
            return None, None, "Saved model feature schema mismatch; retraining"
        if metadata.get("raw_features") != RAW_ML_FEATURES:
            return None, None, "Saved model raw feature schema mismatch; retraining"
        if metadata.get("dataset_fingerprint") != dataset_fingerprint:
            return None, None, "Dataset fingerprint changed; retraining"
        if metadata.get("sklearn_version") != sklearn.__version__:
            return None, None, "scikit-learn version changed; retraining"
        if metadata.get("selection_metric") != selection_metric:
            return None, None, "Selection metric changed; retraining"

        expected_sha = metadata.get("model_sha256")
        actual_sha = compute_file_sha256(model_path)
        if not expected_sha or expected_sha != actual_sha:
            return None, None, "Saved model checksum mismatch; retraining"

        with open(model_path, "rb") as handle:
            saved = pickle.load(handle)

        if not isinstance(saved, dict) or "model" not in saved:
            return None, None, "Saved model payload invalid; retraining"
        if saved.get("version") != MODEL_VERSION or saved.get("features") != FEATURES:
            return None, None, "Saved model inner schema mismatch; retraining"

        metrics = metadata.get("metrics")
        if not isinstance(metrics, dict) or "selected_model_name" not in metrics:
            return None, None, "Saved metadata metrics missing; retraining"

        return (
            saved["model"],
            metrics,
            f"Loaded validated cache: {model_path.name} ({metrics['selected_model_name']})",
        )
    except Exception as exc:
        return None, None, f"Saved model load failed ({type(exc).__name__}: {exc}); retraining"


def _tune_threshold_on_validation(
    y_val: pd.Series | np.ndarray,
    val_proba: np.ndarray,
    metric: str = "F1",
) -> Tuple[float, float, float, bool]:
    """Select decision threshold strictly on validation data using the chosen metric.

    Optimizes F2 when selection_metric == 'F2', otherwise F1 (including for PR-AUC).
    Returns (chosen_threshold, default_val_score, best_val_score, adopted_tuned).
    """
    if metric == "F2":
        scorer = lambda yt, yp: float(fbeta_score(yt, yp, beta=2, zero_division=0))
    else:
        scorer = lambda yt, yp: float(f1_score(yt, yp, zero_division=0))

    default_val_score = scorer(y_val, (val_proba >= 0.50).astype(int))
    best_threshold = 0.50
    best_val_score = default_val_score

    for threshold in [round(0.05 + i * 0.01, 2) for i in range(91)]:
        score = scorer(y_val, (val_proba >= threshold).astype(int))
        if score > best_val_score:
            best_val_score = score
            best_threshold = threshold

    adopted = best_threshold != 0.50 and best_val_score > default_val_score
    return best_threshold, default_val_score, best_val_score, adopted


def _run_cross_validation_summary(
    candidates: Dict[str, Any], X_trainval: pd.DataFrame, y_trainval: pd.Series, n_splits: int = 5
) -> List[Dict[str, Any]]:
    """Compute stratified K-fold CV metrics on train+val (leaving test untouched)."""
    min_class = int(min(y_trainval.sum(), (y_trainval == 0).sum()))
    effective_splits = min(n_splits, min_class)
    if effective_splits < 2:
        return []

    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=42)
    rows: List[Dict[str, Any]] = []
    for name, template in candidates.items():
        f1s: List[float] = []
        f2s: List[float] = []
        aps: List[float] = []
        for tr_idx, va_idx in skf.split(X_trainval, y_trainval):
            est = clone(template)
            est.fit(X_trainval.iloc[tr_idx], y_trainval.iloc[tr_idx])
            va_proba = est.predict_proba(X_trainval.iloc[va_idx])[:, 1]
            va_pred = (va_proba >= 0.50).astype(int)
            va_y = y_trainval.iloc[va_idx]
            f1s.append(float(f1_score(va_y, va_pred, zero_division=0)))
            f2s.append(float(fbeta_score(va_y, va_pred, beta=2, zero_division=0)))
            aps.append(float(average_precision_score(va_y, va_proba)))

        rows.append(
            {
                "Model": name,
                "Folds": effective_splits,
                "CV F1 mean": round(float(np.mean(f1s)), 3),
                "CV F1 std": round(float(np.std(f1s)), 3),
                "CV F2 mean": round(float(np.mean(f2s)), 3),
                "CV PR-AUC mean": round(float(np.mean(aps)), 3),
                "CV PR-AUC std": round(float(np.std(aps)), 3),
            }
        )
    return rows


def train_or_load_model(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    csv_path: Optional[Path] = None,
    selection_metric: str = "F1",
    force_retrain: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a verified cached model+metrics bundle, or train/evaluate/save a fresh one.

    Uses a stratified 60/20/20 split:
    - 60% training split for candidate fitting and calibration comparison
    - 20% validation split for dynamic model selection, Brier check, threshold tuning,
      and permutation importance
    - 20% untouched test split for final unbiased evaluation only
    """
    if selection_metric not in SELECTION_METRIC_KEYS:
        raise ValueError(
            f"Unsupported selection_metric '{selection_metric}'. "
            f"Expected one of {sorted(SELECTION_METRIC_KEYS)}."
        )

    model_path, metadata_path = resolve_cache_paths(model_path, metadata_path, selection_metric)

    ai4i = load_ai4i_data(csv_path=csv_path)
    if ai4i is not None:
        X, y = ai4i[FEATURES], ai4i["label"].astype(int)
        base_source = f"AI4I 2020 benchmark ({len(ai4i):,} rows)"
        failure_modes = get_failure_mode_summary(ai4i)
    else:
        X, y = create_synthetic_training_data()
        base_source = "Synthetic physics fallback (ai4i2020.csv not found)"
        failure_modes = None

    dataset_fingerprint = get_dataset_fingerprint(ai4i, csv_path=csv_path)

    if not force_retrain:
        cached_model, cached_metrics, cache_msg = _try_load_cached_model(
            model_path=model_path,
            metadata_path=metadata_path,
            dataset_fingerprint=dataset_fingerprint,
            selection_metric=selection_metric,
        )
        if cached_model is not None and cached_metrics is not None:
            metrics = dict(cached_metrics)
            metrics["data_source"] = f"{base_source} | {cache_msg}"
            metrics["loaded_from_cache"] = True
            return cached_model, metrics
    else:
        cache_msg = "Forced retrain requested"

    # Stratified 60 / 20 / 20 split
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=42, stratify=y_trainval
    )

    candidates = build_candidate_models()
    model_comparison: List[Dict[str, Any]] = []
    selected_model_name = ""
    best_validation_score = -1.0
    validation_model_selected = None
    validation_proba_selected = None

    for name, candidate in candidates.items():
        candidate.fit(X_train, y_train)
        val_pred = candidate.predict(X_val)
        val_proba = candidate.predict_proba(X_val)[:, 1]
        scores = _score_binary_predictions(y_val, val_pred, val_proba)
        model_comparison.append({"Model": name, **scores})

        if scores[selection_metric] > best_validation_score:
            best_validation_score = float(scores[selection_metric])
            selected_model_name = name
            validation_model_selected = candidate
            validation_proba_selected = val_proba

    # Deterministic physics rule baseline (non-ML reference on identical splits)
    rule_val_pred = predict_physics_rule_baseline(X_val)
    rule_test_pred = predict_physics_rule_baseline(X_test)
    rule_baseline_val = _score_binary_predictions(y_val, rule_val_pred, None)
    rule_baseline_test = _score_binary_predictions(y_test, rule_test_pred, None)

    # Stratified 5-fold CV summary on train+val (test set stays untouched)
    cv_summary = _run_cross_validation_summary(candidates, X_trainval, y_trainval, n_splits=5)

    # Leak-free probability calibration check on validation split via Brier score
    val_brier_uncal = float(brier_score_loss(y_val, validation_proba_selected))
    min_train_class = int(min(y_train.sum(), (y_train == 0).sum()))
    cal_folds = min(5, min_train_class)
    calibration_adopted = False
    val_brier_cal = val_brier_uncal
    val_proba_active = validation_proba_selected

    if cal_folds >= 2:
        cal_checker = CalibratedClassifierCV(
            clone(validation_model_selected), method="sigmoid", cv=cal_folds
        )
        cal_checker.fit(X_train, y_train)
        cal_val_proba = cal_checker.predict_proba(X_val)[:, 1]
        val_brier_cal = float(brier_score_loss(y_val, cal_val_proba))
        if val_brier_cal < val_brier_uncal:
            calibration_adopted = True
            val_proba_active = cal_val_proba

    # Threshold tuning strictly on validation data using the selected metric
    threshold_metric = "F2" if selection_metric == "F2" else "F1"
    best_threshold, default_val_score, best_val_score, adopted_tuned = (
        _tune_threshold_on_validation(y_val, val_proba_active, metric=threshold_metric)
    )
    active_threshold = best_threshold if adopted_tuned else 0.50

    # Validation-set F1 specifically (kept for backward compatibility)
    default_val_f1 = float(
        f1_score(y_val, (val_proba_active >= 0.50).astype(int), zero_division=0)
    )
    best_val_f1 = float(
        f1_score(y_val, (val_proba_active >= best_threshold).astype(int), zero_division=0)
    )

    # Permutation importance on validation split using PR-AUC (imbalance-aware)
    perm = permutation_importance(
        validation_model_selected,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )
    feature_importance = [round(float(v), 5) for v in perm.importances_mean.tolist()]

    # Retrain fresh clone of selected architecture (+ sigmoid calibration if adopted) on train+val
    min_tv_class = int(min(y_trainval.sum(), (y_trainval == 0).sum()))
    if calibration_adopted and min_tv_class >= 2:
        final_model = CalibratedClassifierCV(
            clone(validation_model_selected),
            method="sigmoid",
            cv=min(5, min_tv_class),
        )
    else:
        final_model = clone(validation_model_selected)
        calibration_adopted = False
    final_model.fit(X_trainval, y_trainval)

    test_proba = final_model.predict_proba(X_test)[:, 1]
    default_test_pred = (test_proba >= 0.50).astype(int)
    tuned_test_pred = (test_proba >= best_threshold).astype(int)
    active_test_pred = (test_proba >= active_threshold).astype(int)

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, default_test_pred)),
        "precision": float(precision_score(y_test, default_test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, default_test_pred, zero_division=0)),
        "f1": float(f1_score(y_test, default_test_pred, zero_division=0)),
        "f2": float(fbeta_score(y_test, default_test_pred, beta=2, zero_division=0)),
        "pr_auc": float(average_precision_score(y_test, test_proba)),
        "test_brier_score": float(brier_score_loss(y_test, test_proba)),
        "val_brier_uncalibrated": round(val_brier_uncal, 5),
        "val_brier_calibrated": round(val_brier_cal, 5),
        "calibration_adopted": bool(calibration_adopted),
        "confusion_matrix": confusion_matrix(y_test, default_test_pred).tolist(),
        "active_threshold": float(active_threshold),
        "active_precision": float(precision_score(y_test, active_test_pred, zero_division=0)),
        "active_recall": float(recall_score(y_test, active_test_pred, zero_division=0)),
        "active_f1": float(f1_score(y_test, active_test_pred, zero_division=0)),
        "active_f2": float(fbeta_score(y_test, active_test_pred, beta=2, zero_division=0)),
        "active_accuracy": float(accuracy_score(y_test, active_test_pred)),
        "active_confusion_matrix": confusion_matrix(y_test, active_test_pred).tolist(),
        "classification_report": classification_report(
            y_test, active_test_pred, output_dict=True, zero_division=0
        ),
        "train_split_size": int(len(y_train)),
        "val_split_size": int(len(y_val)),
        "train_size": int(len(y_trainval)),
        "test_size": int(len(y_test)),
        "positive_rate": float(y.mean()),
        "model_comparison": model_comparison,
        "cv_summary": cv_summary,
        "rule_baseline_val": rule_baseline_val,
        "rule_baseline_test": rule_baseline_test,
        "selected_model_name": selected_model_name,
        "selection_metric": selection_metric,
        "threshold_metric": threshold_metric,
        "best_validation_score": round(float(best_validation_score), 3),
        "default_val_score": round(default_val_score, 3),
        "best_val_score": round(best_val_score, 3),
        "default_val_f1": round(default_val_f1, 3),
        "best_val_f1": round(best_val_f1, 3),
        "best_threshold": float(best_threshold),
        "tuned_threshold_adopted": bool(adopted_tuned),
        "tuned_precision": float(precision_score(y_test, tuned_test_pred, zero_division=0)),
        "tuned_recall": float(recall_score(y_test, tuned_test_pred, zero_division=0)),
        "tuned_f1": float(f1_score(y_test, tuned_test_pred, zero_division=0)),
        "tuned_f2": float(fbeta_score(y_test, tuned_test_pred, beta=2, zero_division=0)),
        "feature_importance": feature_importance,
        "feature_importance_scoring": "average_precision",
        "failure_mode_summary": failure_modes,
        "version": MODEL_VERSION,
        "dataset_fingerprint": dataset_fingerprint,
        "sklearn_version": sklearn.__version__,
        "loaded_from_cache": False,
    }

    status_parts = [base_source]
    if cache_msg:
        status_parts.append(cache_msg)
    try:
        payload = {
            "model": final_model,
            "version": MODEL_VERSION,
            "raw_features": RAW_ML_FEATURES,
            "features": FEATURES,
            "dataset_fingerprint": dataset_fingerprint,
            "sklearn_version": sklearn.__version__,
            "selected_model_name": selected_model_name,
            "selection_metric": selection_metric,
            "active_threshold": float(active_threshold),
            "calibration_adopted": bool(calibration_adopted),
        }
        _atomic_write_bytes(model_path, pickle.dumps(payload))

        model_sha256 = compute_file_sha256(model_path)
        metadata_payload = {
            "version": MODEL_VERSION,
            "features": FEATURES,
            "raw_features": RAW_ML_FEATURES,
            "dataset_fingerprint": dataset_fingerprint,
            "sklearn_version": sklearn.__version__,
            "selected_model_name": selected_model_name,
            "selection_metric": selection_metric,
            "model_sha256": model_sha256,
            "metrics": metrics,
        }
        _atomic_write_bytes(
            metadata_path, json.dumps(metadata_payload, indent=2).encode("utf-8")
        )
        status_parts.append(f"Saved model + metadata: {model_path.name}")
    except Exception as exc:
        status_parts.append(f"Warning: could not persist model ({type(exc).__name__}: {exc})")

    metrics["data_source"] = " | ".join(status_parts)
    return final_model, metrics
