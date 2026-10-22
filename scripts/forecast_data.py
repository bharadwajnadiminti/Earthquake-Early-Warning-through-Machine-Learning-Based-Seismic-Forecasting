#!/usr/bin/env python3
"""
forecast_data.py

Configuration and helpers shared by stages 03, 04, 05, 06 and
webapp/inference.py, so the split dates, the horizon set and the
"wide -> long" expansion are defined exactly once.

--------------------------------------------------------------------------
WIDE FEATURE MATRIX
--------------------------------------------------------------------------
Stage 03 writes ONE row per (cell, origin day) with the features and seven
cumulative labels target_h1..target_h7 (target_h{h} = 1 if >= 1 target-
magnitude event occurs in the cell during (day, day + h]). The earlier
"long" layout repeated every feature row seven times, once per
horizon_day, so the file was 7x larger than the information in it and every
consumer paid for that in memory. The model still sees exactly the same
(features, horizon_day) -> label examples: they are produced on the fly
per horizon by `training_examples` (training) and `predict_wide` (scoring).

--------------------------------------------------------------------------
HORIZON HANDLING: CUMULATIVE vs DISCRETE-TIME HAZARD
--------------------------------------------------------------------------
"cumulative" models learn P(event in (t, t+h]) directly with horizon_day
as a feature. Nothing forces P(by day 3) <= P(by day 4), and a tree model
can violate it. Two monotone alternatives are supported:
  - cumulative + a monotone constraint on horizon_day (XGBoost/LightGBM
    `monotone_constraints`), and
  - a discrete-time HAZARD model (Singer & Willett 1993; the standard
    survival-analysis treatment of "time to first event"): it learns
    q_d = P(first event on day t+d | none on days t+1..t+d-1, features at t)
    from examples that are "still at risk" on day d, and composes
        P(event by day h) = 1 - prod_{d<=h} (1 - q_d),
    which rises with h by construction. training_examples(kind="hazard") builds those
    examples from the same cumulative labels: day d is at risk iff
    target_h{d-1} = 0, and its label is target_h{d}.

--------------------------------------------------------------------------
CHRONOLOGICAL SPLIT (fixed dates)
--------------------------------------------------------------------------
  train: origin day <= TRAIN_END - 7 days   (every label window closes by TRAIN_END)
  val:   TRAIN_END < day <= VAL_END - 7 days
  test:  day > VAL_END
With the 2025-01-01 -> 2026-10 catalog this is ~70% / 15% / 15% of the
origin days (the proportions the earlier fraction-based split used), but
fixed dates keep the split identical when the catalog is refreshed, so
results from different runs are comparable.
The 7-day purge at each boundary means no training label is computed from
events inside the validation period, and no validation label from events
inside the test period. Static per-cell quantities (active-cell selection,
completeness magnitude Mc) use only events up to TRAIN_END - see stage 03.
"""

import numpy as np
import pandas as pd

FORECAST_HORIZON_DAYS = 7
HORIZONS = list(range(1, FORECAST_HORIZON_DAYS + 1))
TARGET_COLS = [f"target_h{h}" for h in HORIZONS]
NON_FEATURE_COLS = ["day"] + TARGET_COLS

TRAIN_END = pd.Timestamp("2026-03-31", tz="UTC")
VAL_END = pd.Timestamp("2026-07-15", tz="UTC")
PURGE = pd.Timedelta(days=FORECAST_HORIZON_DAYS)

FEATURE_MATRIX_PATH = "../outputs/03_features/03_feature_matrix.parquet"


def split_masks(day):
    day = pd.Series(day)
    train = (day <= TRAIN_END - PURGE).to_numpy()
    val = ((day > TRAIN_END) & (day <= VAL_END - PURGE)).to_numpy()
    test = (day > VAL_END).to_numpy()
    return train, val, test


def load_matrix(path=FEATURE_MATRIX_PATH, columns=None, start=None, end=None):
    """Read the wide parquet matrix, optionally only some columns and only
    origin days in [start, end] (pushed down to the parquet reader, so the
    rest of the file is never loaded)."""
    def utc(ts):
        ts = pd.Timestamp(ts)
        return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

    filters = []
    if start is not None:
        filters.append(("day", ">=", utc(start)))
    if end is not None:
        filters.append(("day", "<=", utc(end)))
    df = pd.read_parquet(path, columns=columns, filters=filters or None)
    if "day" in df.columns:
        df["day"] = pd.to_datetime(df["day"], utc=True)
    return df


def base_feature_columns(columns):
    """Horizon-independent feature columns of a wide matrix."""
    return [c for c in columns if c not in NON_FEATURE_COLS]


def model_matrix(wide, horizon, base_cols, nan_cols, imputer, feature_order):
    """The model input for every row of `wide` at one horizon_day:
    missing-indicators for `nan_cols`, median imputation (imputer fit on the
    train split), horizon_day column, columns in `feature_order`."""
    X = wide[base_cols].copy()
    for c in nan_cols:
        X[f"{c}_missing"] = X[c].isna().astype(np.int8)
    X[base_cols] = imputer.transform(X[base_cols]).astype(np.float32)
    X["horizon_day"] = np.int8(horizon)
    return X[feature_order]


def predict_wide(predict_fn, wide, base_cols, nan_cols, imputer, feature_order, chunk=500_000):
    """(n_rows, 7) array of predict_fn(X) for every row and horizon_day.
    Chunked so no more than `chunk` model-input rows exist at once."""
    out = np.empty((len(wide), len(HORIZONS)), dtype=np.float64)
    for start in range(0, len(wide), chunk):
        part = wide.iloc[start:start + chunk]
        for j, h in enumerate(HORIZONS):
            out[start:start + chunk, j] = predict_fn(
                model_matrix(part, h, base_cols, nan_cols, imputer, feature_order), h)
    return out


def training_examples(wide, base_cols, nan_cols, imputer, feature_order, kind="cumulative",
                      neg_rate=1.0, seed=42, label_cutoff=None):
    """Long training examples (X, y, sample_weight, day), one block per
    horizon_day, sorted chronologically.

    kind="cumulative": every row at every h, label = target_h{h}.
    kind="hazard":     discrete-time hazard examples - for day d = 1..7 only
                       rows with no event yet (target_h{d-1} == 0; every
                       row is at risk on d = 1), label = 1 if the first
                       event falls on day d (= target_h{d} for those rows).
    (Any other kind, e.g. "cumulative_mono", builds cumulative examples.)

    label_cutoff: keep, per horizon, only rows whose label window has closed
    by that date (day + h <= label_cutoff) - used by the backtest so no
    training label looks past its cutoff (asserted, not just filtered).

    Negative downsampling: every positive example is kept, each negative one
    with probability `neg_rate` and weight 1/neg_rate, so the weighted
    class balance - and the probability scale - is unchanged in expectation
    (importance weighting for rare events). neg_rate=1.0 keeps everything."""
    rng = np.random.default_rng(seed)
    Xs, ys, ws, ds = [], [], [], []
    for h in HORIZONS:
        part = wide
        if label_cutoff is not None:
            part = part[part["day"] + pd.Timedelta(days=h) <= label_cutoff]
        if kind == "hazard" and h > 1:
            part = part[part[f"target_h{h - 1}"].to_numpy() == 0]
        y = part[f"target_h{h}"].to_numpy().astype(np.int8)
        keep = (y == 1) | (rng.random(len(y)) < neg_rate)
        part = part[keep]
        if label_cutoff is not None:
            assert (part["day"] + pd.Timedelta(days=h) <= label_cutoff).all(), "LEAK: label after cutoff"
        Xs.append(model_matrix(part, h, base_cols, nan_cols, imputer, feature_order))
        ys.append(y[keep])
        ws.append(np.where(y[keep] == 1, 1.0, 1.0 / neg_rate).astype(np.float32))
        ds.append(part["day"].to_numpy())
    X = pd.concat(Xs, ignore_index=True)
    day = np.concatenate(ds)
    order = np.argsort(day, kind="stable")  # chronological
    return (X.iloc[order].reset_index(drop=True), np.concatenate(ys)[order],
            np.concatenate(ws)[order], day[order])


def hazard_to_cumulative(q):
    """(n_rows, 7) daily hazards -> (n_rows, 7) P(event by day h)."""
    return 1.0 - np.cumprod(1.0 - np.clip(q, 0.0, 1.0), axis=1)


def predict_classifier_cumulative(model, kind, wide, base_cols, nan_cols, imputer, feature_order):
    """(n_rows, 7) uncalibrated P(event by day h) for a classifier with
    predict_proba (trees, AdaBoost) of either kind. For ANY registered
    model, neural nets included, use model_registry.predict_cumulative."""
    out = predict_wide(lambda X, h: model.predict_proba(X)[:, 1], wide, base_cols, nan_cols, imputer, feature_order)
    return hazard_to_cumulative(out) if kind == "hazard" else out


def long_frame(wide, extra_cols=()):
    """Long (cell, day, horizon_day, target) frame for scoring/baselines -
    id columns plus `extra_cols` only, never the full feature set."""
    keep = ["day", "cell_lat", "cell_lon", *extra_cols]
    frames = []
    for h in HORIZONS:
        f = wide[keep].copy()
        f["horizon_day"] = np.int8(h)
        f["target"] = wide[f"target_h{h}"].to_numpy().astype(np.int8)
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def flatten_wide(arr):
    """(n_rows, 7) -> long order used by long_frame (all rows at h=1, then h=2, ...)."""
    return np.asarray(arr).T.reshape(-1)
