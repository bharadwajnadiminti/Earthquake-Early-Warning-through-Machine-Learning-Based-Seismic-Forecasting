#!/usr/bin/env python3
"""
model_search.py

Step-4 model search used by stage 05 (imported; not a pipeline stage):
a randomised hyperparameter search over XGBoost and LightGBM that also
searches the HORIZON handling (scripts/common.py):

  kind = "cumulative"       P(event by day h) learned directly
         "cumulative_mono"  same, with a monotone-increasing constraint on
                            horizon_day (so P(by day h) <= P(by day h+1))
         "hazard"           discrete-time hazard q_d, composed into
                            P(by day h) = 1 - prod_{d<=h}(1 - q_d)

Also searched: class weighting (scale_pos_weight = negatives/positives,
or none). Weighting changes the scale of the raw output, so early
stopping uses AUC (scale-free), and every trial is scored the way the
final models are used - CALIBRATED: a Platt map is fit on the first half
of the hold-out days and log-loss (primary; a proper scoring rule) and
PR-AUC are measured on the second half. All trials are scored on the SAME
target, the cumulative label for all 7 horizons, which is what makes
hazard and cumulative models comparable. Validation and test are never
touched.

Hold-out: the trials fit on the first 75% of training days and are scored
on the last SEARCH_HOLDOUT_FRAC, with a 7-day purge in between. The chosen
configuration is then refit on all training examples in stage 05.
"""

import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import average_precision_score, log_loss
from xgboost import XGBClassifier

import calibration
import common

SEARCH_HOLDOUT_FRAC = 0.25   # last 25% of training days = the search's hold-out (purged)
SEARCH_FRAC = 1.0            # share of training origins used by the search (1.0 = all; lower for big data)
KINDS = ["cumulative", "cumulative_mono", "hazard"]


def sample_xgb(rng):
    return {"weighted": bool(rng.random() < 0.5),
            "max_depth": int(rng.integers(2, 8)), "learning_rate": float(10 ** rng.uniform(-1.7, -0.8)),
            "min_child_weight": float(10 ** rng.uniform(0, 2)), "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.5, 1.0)), "reg_lambda": float(10 ** rng.uniform(-1, 1.3)),
            "gamma": float(rng.choice([0.0, 0.0, 0.5, 2.0]))}


def sample_lgbm(rng):
    return {"weighted": bool(rng.random() < 0.5),
            "num_leaves": int(rng.choice([7, 15, 31, 63, 127])), "learning_rate": float(10 ** rng.uniform(-1.7, -0.8)),
            "min_child_samples": int(10 ** rng.uniform(1.3, 3)), "subsample": float(rng.uniform(0.6, 1.0)),
            "subsample_freq": 1, "colsample_bytree": float(rng.uniform(0.5, 1.0)),
            "reg_lambda": float(10 ** rng.uniform(-1, 1.3)), "min_split_gain": float(rng.choice([0.0, 0.0, 0.1]))}


def build_model(library, params, kind, feature_order, n_estimators=3000, n_jobs=-1, seed=42, early=True, spw=1.0):
    """params may carry "weighted" (search flag): replaced by scale_pos_weight=spw if True."""
    params = dict(params)
    if params.pop("weighted", False):
        params["scale_pos_weight"] = spw
    mono = kind == "cumulative_mono"
    if library == "xgboost":
        extra = {"monotone_constraints": {"horizon_day": 1}} if mono else {}
        return XGBClassifier(n_estimators=n_estimators, objective="binary:logistic", tree_method="hist",
                             eval_metric="auc", early_stopping_rounds=50 if early else None,
                             random_state=seed, n_jobs=n_jobs, **extra, **params)
    extra = {"monotone_constraints": [1 if c == "horizon_day" else 0 for c in feature_order],
             "monotone_constraints_method": "advanced"} if mono else {}
    return LGBMClassifier(n_estimators=n_estimators, objective="binary", random_state=seed, n_jobs=n_jobs,
                          verbose=-1, **extra, **params)


def fit_model(model, library, X, y, w, Xe, ye, we):
    if library == "xgboost":
        model.fit(X, y, sample_weight=w, eval_set=[(Xe, ye)], sample_weight_eval_set=[we], verbose=False)
        model.best_n_ = int(model.best_iteration) + 1
    else:
        model.fit(X, y, sample_weight=w, eval_set=[(Xe, ye)], eval_sample_weight=[we], eval_metric="auc",
                  callbacks=[early_stopping(50, first_metric_only=True, verbose=False), log_evaluation(0)])
        model.best_n_ = int(model.best_iteration_ or model.n_estimators)
    return model


def examples(kind, wide, prep, neg_rate, seed):
    fn = common.hazard_training_rows if kind == "hazard" else common.training_rows
    return fn(wide, *prep, neg_rate=neg_rate, seed=seed)


def score_cumulative(model, kind, wide, prep):
    """Calibrated hold-out score: Platt map fit on the first half of the
    hold-out days, log-loss and PR-AUC on the second half (all 7 horizons)."""
    p = common.predict_cumulative(model, kind, wide, *prep)
    y = wide[common.TARGET_COLS].to_numpy()
    days = np.sort(wide["day"].unique())
    first = (wide["day"] < days[len(days) // 2]).to_numpy()
    cal = calibration.fit_one("platt", p[first].ravel(), y[first].ravel())
    pf = calibration.apply(cal, p[~first].ravel())
    yf = y[~first].ravel()
    return float(log_loss(yf, pf, labels=[0, 1])), float(average_precision_score(yf, pf))


def holdout_start(train_wide):
    days = np.sort(train_wide["day"].unique())
    return pd.Timestamp(days[int(len(days) * (1 - SEARCH_HOLDOUT_FRAC))])


def random_search(train_wide, prep, n_trials, neg_rate, seed=42, libraries=("xgboost", "lightgbm"), log=print):
    """Returns (results DataFrame, {library: best trial dict})."""
    rng = np.random.default_rng(seed)
    sub = train_wide.sample(frac=SEARCH_FRAC, random_state=seed) if SEARCH_FRAC < 1 else train_wide
    start = holdout_start(train_wide)
    fit_w = sub[sub["day"] <= start - common.PURGE]
    hold_w = sub[sub["day"] >= start]
    log(f"Search: {len(fit_w):,} fit origins (< {start.date()} - 7 d purge), {len(hold_w):,} hold-out origins, "
        f"{n_trials} trials per library, kinds {KINDS}")
    # Trials are grouped by horizon kind and each kind's examples are built,
    # used and freed in turn - holding all three kinds' example matrices at
    # once does not fit this machine's memory. Parameters are drawn up front
    # in the same order, so results do not depend on the grouping.
    plan = []
    for library in libraries:
        sampler = sample_xgb if library == "xgboost" else sample_lgbm
        plan += [(library, KINDS[t % len(KINDS)], sampler(rng)) for t in range(n_trials)]
    rows = []
    for kind in KINDS:
        data = examples(kind, fit_w, prep, neg_rate, seed) + examples(kind, hold_w, prep, 0.3, seed + 1)
        Xf, yf, wf, _, Xe, ye, we, _ = data
        for library, k, params in plan:
            if k != kind:
                continue
            t0 = time.time()
            spw = float((yf == 0).sum() / max((yf == 1).sum(), 1))
            m = fit_model(build_model(library, params, kind, prep[3], spw=spw), library, Xf, yf, wf, Xe, ye, we)
            ll, ap = score_cumulative(m, kind, hold_w, prep)
            rows.append({"library": library, "kind": kind, "params": params, "best_n_estimators": m.best_n_,
                         "holdout_log_loss": ll, "holdout_pr_auc": ap, "seconds": time.time() - t0})
            log(f"  {library:8s} {kind:15s} log-loss={ll:.5f} PR-AUC={ap:.4f} n={m.best_n_:4d} "
                f"({time.time() - t0:.0f}s) {params}")
        del data, Xf, Xe
    res = pd.DataFrame(rows)
    best = {lib: res[res["library"] == lib].sort_values("holdout_log_loss").iloc[0].to_dict() for lib in libraries}
    return res, best
