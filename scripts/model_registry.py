#!/usr/bin/env python3
"""
model_registry.py

One place that knows how to load and run every trained model, so stages
05 and 06 and webapp/inference.py cannot drift apart (imported; not a
pipeline stage).

Stage 04 writes outputs/04_models/04_model_registry.json, one entry per
model trained on the current data:

  {"xgboost": {"display_name": "XGBoost", "family": "boosted_trees",
               "kind": "cumulative" | "cumulative_mono" | "hazard" | "multihorizon_nn",
               "file": "04_model_xgboost.pkl", "prep_file": null,
               "calibrator": "04_calibrator_xgboost.json",
               "val_log_loss": <calibrated log-loss on the validation hold-out>,
               ...}, ...}

`predict_cumulative` returns the UNCALIBRATED (n_rows, 7) P(event by day h)
for any entry; `calibrated` applies the entry's calibrator. "Best model" =
lowest validation log-loss (chosen without looking at the test split).
"""

import json
from pathlib import Path

import joblib
import numpy as np

import calibration
import common

REGISTRY_FILE = "04_model_registry.json"
SEQUENCES_PATH = "../outputs/03_features/03_daily_sequences.npz"


def read_registry(models_dir):
    path = Path(models_dir) / REGISTRY_FILE
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_model(models_dir, entry):
    models_dir = Path(models_dir)
    if entry["kind"] == "multihorizon_nn":
        import deep_models   # TensorFlow is only imported when a neural model is used
        return deep_models.NeuralForecaster.load(models_dir / entry["file"], models_dir / entry["prep_file"])
    return joblib.load(models_dir / entry["file"])


def load_calibrator(models_dir, entry):
    path = Path(models_dir) / entry["calibrator"]
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_all(models_dir):
    """{key: (entry, model, calibrator)} for every registered model."""
    reg = read_registry(models_dir)
    return {k: (e, load_model(models_dir, e), load_calibrator(models_dir, e)) for k, e in reg.items()}


def predict_cumulative(entry, model, wide, prep, seq_store=None):
    """(n_rows, 7) uncalibrated P(event by day h). prep = (base_cols,
    nan_cols, imputer, feature_order) from 04_feature_columns.json /
    04_imputer.pkl (ignored by neural models, which carry their own)."""
    if entry["kind"] == "multihorizon_nn":
        return model.predict_cumulative(wide, seq_store)
    kind = "hazard" if entry["kind"] == "hazard" else "cumulative"
    return common.predict_cumulative(model, kind, wide, *prep)


def calibrated(cal, raw_wide):
    """Apply a calibrator to an (n_rows, 7) array, horizon by horizon."""
    raw_wide = np.asarray(raw_wide, dtype=float)
    h = np.broadcast_to(np.asarray(common.HORIZONS), raw_wide.shape)
    return calibration.apply(cal, raw_wide.ravel(), h.ravel()).reshape(raw_wide.shape)


def best_key(registry):
    return min(registry, key=lambda k: registry[k]["val_log_loss"])
