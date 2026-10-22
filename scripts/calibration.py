#!/usr/bin/env python3
"""
calibration.py

Post-hoc probability calibration, fit on the VALIDATION split (never on
test). Imported by stages 05, 06, 09 and 08_webapp/inference.py.

Why: a classifier's raw score is only a ranking unless it is calibrated.
Stage 05 used to train with class re-weighting (XGBoost scale_pos_weight
~27, AdaBoost class_weight='balanced'), which inflates every score - the
test set's mean predicted probability was ~0.25 against a real event rate
of ~0.04, and Brier scores were 3-4x worse than predicting the base rate.
Re-weighting is now removed where a retrain is affordable, and every model
additionally gets a calibration map from raw score to probability.

Candidates (all monotone in the raw score for a fixed horizon_day, so the
ranking - and therefore ROC-AUC - is essentially unchanged):
  - "platt":    logistic regression on logit(raw score)  (2 parameters)
  - "platt_h":  logistic regression on [logit(raw), horizon_day,
                logit(raw) * horizon_day]  (4 parameters; lets the map
                differ by horizon, since raw scores were inflated by a
                different factor at horizon 1 than at horizon 7)
  - "isotonic": isotonic regression on the raw score (non-parametric)
For models whose forecast is monotone in horizon_day by construction
(hazard, monotone-constrained, multi-horizon neural nets) only the
horizon-independent maps (platt, isotonic) are allowed: a single monotone
map g preserves P(by day h) <= P(by day h+1), while platt_h's per-horizon
slope could reorder them.

The candidate is chosen by log-loss on the LATER half of the validation
split after fitting on the earlier half (a chronological hold-out inside
validation, so the choice is not made on the data it is scored on), then
refit on the whole validation split.

Calibrators are stored as plain JSON (coefficients / isotonic breakpoints),
not pickles, so the web app can apply them without importing this
project's classes.
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

EPS = 1e-6
METHODS = ("platt", "platt_h", "isotonic")


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _design(method, p, h):
    z = _logit(p)
    if method == "platt":
        return z[:, None]
    h = np.asarray(h, dtype=float)
    return np.column_stack([z, h, z * h])


def fit_one(method, p, y, h=None):
    if method == "isotonic":
        iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(p, y)
        return {"method": "isotonic", "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(_design(method, p, h), y)
    return {"method": method, "coef": lr.coef_.ravel().tolist(), "intercept": float(lr.intercept_[0])}


def apply(cal, p, h=None):
    """Map raw scores `p` (and horizon_day `h`, needed by platt_h) to
    calibrated probabilities. `cal` is a dict from fit_one/fit_calibrator;
    None means "no calibrator" and returns p unchanged."""
    p = np.asarray(p, dtype=float)
    if cal is None:
        return p
    if cal["method"] == "isotonic":
        out = np.interp(p, cal["x"], cal["y"])
    else:
        z = _design(cal["method"], p, h) @ np.asarray(cal["coef"]) + cal["intercept"]
        out = 1.0 / (1.0 + np.exp(-z))
    return np.clip(out, EPS, 1 - EPS)


MONOTONE_SAFE = ("platt", "isotonic")


def fit_calibrator(p_val, y_val, h_val, day_val, methods=METHODS):
    """Choose a method on a chronological split of the validation rows,
    refit it on all of them. Returns the calibrator dict with a
    'selection' entry recording every candidate's hold-out log-loss."""
    p_val, y_val, h_val = np.asarray(p_val, float), np.asarray(y_val), np.asarray(h_val)
    day_val = np.asarray(day_val)
    days = np.sort(np.unique(day_val))
    split_day = days[len(days) // 2]
    first, second = day_val < split_day, day_val >= split_day

    scores = {"uncalibrated": float(log_loss(y_val[second], np.clip(p_val[second], EPS, 1 - EPS), labels=[0, 1]))}
    for m in methods:
        cal = fit_one(m, p_val[first], y_val[first], h_val[first])
        scores[m] = float(log_loss(y_val[second], apply(cal, p_val[second], h_val[second]), labels=[0, 1]))
    best = min(methods, key=lambda m: scores[m])
    cal = fit_one(best, p_val, y_val, h_val)
    cal["selection"] = {"holdout_log_loss": scores, "chosen": best,
                        "fit_rows": int(len(y_val)), "holdout_split_day": str(split_day)}
    return cal
