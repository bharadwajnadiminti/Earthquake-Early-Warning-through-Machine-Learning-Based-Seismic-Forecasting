#!/usr/bin/env python3
"""
05_train_models.py

Chronological train/val/test split + time-ordered cross-validated tuning
for the candidate models specified in the project proposal:

  1. AdaBoost + Decision Tree   (estimator__max_depth in [2,5,7],
                                  n_estimators in {200,300,400,500,600},
                                  learning_rate=0.6 fixed)
  2. AdaBoost + Random Forest   (n_estimators in {200,700},
                                  estimator__max_features in {'sqrt','log2'})
  3. XGBoost                    (booster='gbtree', objective='binary:logistic',
                                  centered on max_depth=6, eta=0.03,
                                  num_boost_round=2000 with early stopping)

--------------------------------------------------------------------------
IMPLEMENTATION NOTES / DEVIATIONS FROM THE PROPOSAL DECK (documented, not
silent)
--------------------------------------------------------------------------
- algorithm='SAMME': scikit-learn 1.6+ (this project uses 1.9.1) removed the
  `algorithm` parameter from AdaBoostClassifier entirely and removed
  SAMME.R - SAMME is now the ONLY algorithm it runs. So the deck's
  algorithm='SAMME' requirement is met automatically; passing the argument
  explicitly would raise a TypeError on this sklearn version. Also renamed:
  `base_estimator` -> `estimator`.
- AdaBoost + Random Forest compute budget: nesting a full RandomForest
  (sklearn default: 100 trees each) as AdaBoost's per-round weak learner,
  boosted up to 700 rounds, means up to 70,000 trees for one candidate
  model fit. The deck does not specify the *inner* RF's own
  n_estimators/max_depth, so this script fixes them small
  (n_estimators=15, max_depth=4) - a deliberate, documented compute-budget
  choice, not an oversight.
- XGBoost + early stopping: sklearn's GridSearchCV cannot pass a per-fold
  eval_set (required for early stopping), so XGBoost tuning is a manual
  grid search over the same time-ordered folds, with early stopping inside
  every fold fit. `--xgb-params <json>` skips the search and reuses the
  hyperparameters in that file (used when only the DATA changed, so the
  effect of new data is not mixed up with a new hyperparameter search).
- Class imbalance and calibration: the models counter-weight the positive
  class (XGBoost scale_pos_weight = weighted negatives / positives on the
  train split; AdaBoost class_weight='balanced'). Weighting inflates the
  raw outputs, so every model gets a calibration map fit on the
  validation split (scripts/calibration.py, 05_calibrator_<name>.json) and
  only calibrated probabilities are reported or shown. Removing the
  weighting was tested and is worse (validation log-loss 0.1094 vs 0.1068,
  test PR-AUC 0.330 vs 0.389; outputs/experiments/step2_unweighted_xgboost/).
  `--calibrate-only` refits the calibrators for the models already on disk.
- Wide matrix + negative downsampling: stage 04 writes one row per
  (cell, origin day) with labels target_h1..h7 (scripts/common.py). The
  (features, horizon_day) -> label training examples are generated here,
  per horizon. Optional negative downsampling (--neg-rate < 1, default 1 =
  keep everything): every positive is kept and each negative with
  probability neg-rate, weighted 1/neg-rate (importance weighting: the
  weighted class balance, and so the probability scale, is unchanged in
  expectation). Only needed for much larger matrices.

--------------------------------------------------------------------------
SPLIT / LEAKAGE CONTROL
--------------------------------------------------------------------------
Fixed-date chronological split (common.split_masks): train = origins up to
common.TRAIN_END minus 7 days, val = up to common.VAL_END minus 7 days,
test = after common.VAL_END. The 7-day purge means no training label is
computed from events inside validation, and no validation label from
events inside test. Cross-validation inside train uses the same idea
(`purged_day_folds`): expanding-window folds split on DAYS, with a 7-day
purge before each validation fold, so no fold's training labels overlap
its validation period. (Earlier versions approximated the purge with a row
count in TimeSeriesSplit(gap=...); splitting on days is exact.)

Missing values: a `<col>_missing` indicator is added for every column with
any NaN, then NaNs are median-imputed using an imputer FIT ON THE TRAIN
SPLIT ONLY and applied unchanged to val/test.

Stale models: `05_model_manifest.json` records which data each model was
trained on. When a run trains some models and `--skip`s others, any
skipped model trained on DIFFERENT data (or a different feature set) is
moved to outputs/05_models/superseded/ instead of being left next to the
new models, so stage 06 and the web app never present a model trained on
other data as if it were current.

Input:  ../outputs/04_features/04_feature_matrix.parquet
Output: ../outputs/05_models/05_model_<name>.pkl               (fitted model)
        ../outputs/05_models/05_<name>_best_params.json
        ../outputs/05_models/05_<name>_cv_results.csv
        ../outputs/05_models/05_calibrator_<name>.json         (validation-fit calibration map)
        ../outputs/05_models/05_imputer.pkl
        ../outputs/05_models/05_split_summary.json
        ../outputs/05_models/05_feature_columns.json
        ../outputs/05_models/05_model_manifest.json
"""

import argparse
import itertools
import json
import shutil
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import calibration
import common

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

FORECAST_HORIZON_DAYS = common.FORECAST_HORIZON_DAYS
CV_N_SPLITS = 5
NEG_RATE = 1.0             # training negatives kept (weighted 1/NEG_RATE), see docstring
VAL_NEG_RATE = 1.0         # same, for the early-stopping eval set only (calibration uses all of val)

MODEL_FILES = {"adaboost_dt": "05_model_adaboost_dt.pkl", "adaboost_rf": "05_model_adaboost_rf.pkl",
               "xgboost": "05_model_xgboost.pkl"}
MODEL_ARTIFACTS = {k: [f"05_model_{k}.pkl", f"05_calibrator_{k}.json", f"05_{k}_best_params.json",
                       f"05_{k}_cv_results.csv"] for k in MODEL_FILES}


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def flush_artifacts(artifacts):
    """Write every queued (path, writer) pair. Called only after all models
    have finished training, so outputs/05_models/ never holds a new feature
    schema alongside a previous run's models."""
    print(f"\nWriting {len(artifacts)} artifacts to disk...")
    for path, writer in artifacts:
        writer(path)
        print(f"  wrote {path.name}")


def purged_day_folds(days, n_splits, purge_days=FORECAST_HORIZON_DAYS):
    """Expanding-window time-series folds split on unique DAYS (rows must be
    sorted by day). Fold k validates on the k-th of n_splits+1 equal day
    blocks after the first and trains on every row whose origin day is at
    least `purge_days` before that block starts."""
    days = np.asarray(days)
    uniq = np.unique(days)
    edges = np.linspace(0, len(uniq), n_splits + 2).astype(int)
    folds = []
    for k in range(1, n_splits + 1):
        val_start, val_end = uniq[edges[k]], uniq[min(edges[k + 1], len(uniq) - 1)]
        tr = np.where(days < val_start - np.timedelta64(purge_days, "D"))[0]
        va = np.where((days >= val_start) & ((days < val_end) if k < n_splits else (days <= val_end)))[0]
        folds.append((tr, va))
    return folds


def calibrate_on_val(model, val, prep):
    """Calibration map for `model`, fit on EVERY validation row and horizon
    (not the downsampled eval set) - see calibration.py."""
    raw = common.predict_wide(lambda X, h: model.predict_proba(X)[:, 1], val, *prep)
    y = common.flatten_wide(val[common.TARGET_COLS].to_numpy())
    h = np.repeat(common.HORIZONS, len(val))
    d = np.tile(val["day"].to_numpy(), len(common.HORIZONS))
    cal = calibration.fit_calibrator(common.flatten_wide(raw), y, h, d)
    sel = cal["selection"]
    print(f"  calibrator={sel['chosen']}  validation hold-out log-loss "
          + ", ".join(f"{m}={v:.4f}" for m, v in sel["holdout_log_loss"].items()))
    return cal


def run_gridsearch(name, estimator, param_grid, X, y, w, folds, n_jobs=-1):
    print(f"\n=== {name}: GridSearchCV over {param_grid} ===")
    t0 = time.time()
    gs = GridSearchCV(estimator, param_grid, scoring="roc_auc", cv=folds, n_jobs=n_jobs, refit=True, verbose=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gs.fit(X, y, sample_weight=w)
    elapsed = time.time() - t0
    print(f"{name}: best CV roc_auc={gs.best_score_:.4f}  best_params={gs.best_params_}  ({elapsed:.1f}s)")
    return gs, elapsed


def train_xgboost(X, y, w, folds, X_val, y_val, w_val, grid, fixed_params):
    """Manual grid search with early stopping per fold, then a final refit on
    all training rows with early stopping on the (outer) validation split.
    A grid with a single combination skips the search."""
    t0 = time.time()
    keys = list(grid.keys())
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]
    results = []
    if len(combos) > 1:
        print(f"\n=== xgboost: manual grid search over {grid} (purged day folds + early stopping) ===")
        for combo in combos:
            fold_scores = []
            for tr_idx, va_idx in folds:
                params = {**fixed_params, **combo}
                model = XGBClassifier(**params)
                model.fit(X.iloc[tr_idx], y[tr_idx], sample_weight=w[tr_idx],
                          eval_set=[(X.iloc[va_idx], y[va_idx])], sample_weight_eval_set=[w[va_idx]],
                          verbose=False)
                proba = model.predict_proba(X.iloc[va_idx])[:, 1]
                fold_scores.append(roc_auc_score(y[va_idx], proba, sample_weight=w[va_idx]))
            mean_score = float(np.mean(fold_scores))
            results.append({**combo, "mean_test_roc_auc": mean_score, "fold_scores": fold_scores})
            print(f"  {combo} -> mean CV roc_auc={mean_score:.4f}")
        best = max(results, key=lambda r: r["mean_test_roc_auc"])
        best_params = {k: best[k] for k in keys}
    else:
        best_params = combos[0]
        print(f"\n=== xgboost: fixed hyperparameters {best_params} (no search) ===")
    model = XGBClassifier(**{**fixed_params, **best_params})
    model.fit(X, y, sample_weight=w, eval_set=[(X_val, y_val)], sample_weight_eval_set=[w_val], verbose=False)
    elapsed = time.time() - t0
    print(f"xgboost total tuning + refit time: {elapsed:.1f}s, best_iteration={model.best_iteration}")
    return model, results, best_params, elapsed


def quarantine_stale_models(outdir, manifest, fingerprint, trained_keys):
    """Move artifacts of models that were NOT retrained in this run and were
    trained on different data into outdir/superseded/ (see docstring)."""
    moved = []
    for key, files in MODEL_ARTIFACTS.items():
        if key in trained_keys or not (outdir / MODEL_FILES[key]).exists():
            continue
        if manifest.get(key, {}).get("data_fingerprint") == fingerprint:
            continue
        dest = outdir / "superseded"
        dest.mkdir(exist_ok=True)
        for fname in files:
            if (outdir / fname).exists():
                shutil.move(str(outdir / fname), str(dest / fname))
        manifest.pop(key, None)
        moved.append(key)
    if moved:
        print(f"\nMoved models trained on other data to {outdir / 'superseded'}: {moved}")
    return manifest


def main():
    p = argparse.ArgumentParser(description="Train + tune the candidate models (stage 05).")
    p.add_argument("--input", type=str, default=common.FEATURE_MATRIX_PATH)
    p.add_argument("--outdir", type=str, default="../outputs/05_models")
    p.add_argument("--cv-splits", type=int, default=CV_N_SPLITS)
    p.add_argument("--skip", type=str, default="", help="Comma-separated model names to skip, e.g. 'adaboost_rf'")
    p.add_argument("--calibrate-only", action="store_true",
                   help="Do not train: refit 05_calibrator_<name>.json for the models already in --outdir.")
    p.add_argument("--neg-rate", type=float, default=NEG_RATE)
    p.add_argument("--xgb-params", type=str, default=None,
                   help="Reuse best_params from this JSON (e.g. a previous 05_xgboost_best_params.json) "
                        "instead of running the XGBoost grid search.")
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    print(f"Loading {args.input} ...")
    df = common.load_matrix(args.input)
    print(f"Loaded {len(df):,} (cell, origin day) rows, {df['day'].min()} -> {df['day'].max()}")
    tr_m, va_m, te_m = common.split_masks(df["day"])
    train, val, test = df[tr_m], df[va_m], df[te_m]
    base_cols = common.base_feature_columns(df.columns)
    nan_cols = [c for c in base_cols if df[c].isna().any()]
    fingerprint = {"input": str(args.input), "rows": int(len(df)),
                   "day_range": [str(df["day"].min()), str(df["day"].max())],
                   "base_columns": base_cols}
    del df
    for name, part in (("train", train), ("val", val), ("test", test)):
        rates = part[common.TARGET_COLS].mean().round(4).tolist()
        print(f"  {name}: {len(part):,} rows, {part['day'].min().date()} -> {part['day'].max().date()}, "
              f"positive rate h1..h7 = {rates}")

    imputer = SimpleImputer(strategy="median").fit(train[base_cols])
    feature_order = ["horizon_day"] + base_cols + [f"{c}_missing" for c in nan_cols]
    prep = (base_cols, nan_cols, imputer, feature_order)
    print(f"\nFeature columns ({len(feature_order)}): {feature_order}")
    print(f"Columns needing missing-indicator + median imputation: {nan_cols}")

    if args.calibrate_only:
        artifacts = []
        print("\n--calibrate-only: fitting calibrators on the validation split for existing models")
        for key, fname in MODEL_FILES.items():
            if key in skip or not (outdir / fname).exists():
                continue
            print(f" {key}:")
            cal = calibrate_on_val(joblib.load(outdir / fname), val, prep)
            artifacts.append((outdir / f"05_calibrator_{key}.json", lambda p, cal=cal: _write_json(p, cal)))
        flush_artifacts(artifacts)
        return

    t0 = time.time()
    Xtr, ytr, wtr, dtr = common.training_rows(train, *prep, neg_rate=args.neg_rate, seed=RANDOM_SEED)
    Xva, yva, wva, _ = common.training_rows(val, *prep, neg_rate=VAL_NEG_RATE, seed=RANDOM_SEED + 1)
    print(f"\nTraining examples: {len(Xtr):,} ({int(ytr.sum()):,} positive; negatives kept at rate "
          f"{args.neg_rate}, weight {1/args.neg_rate:.2f}). Early-stopping eval set: {len(Xva):,} "
          f"({time.time() - t0:.0f}s to build)")
    folds = purged_day_folds(dtr, args.cv_splits)
    print(f"CV: {args.cv_splits} expanding-window folds split on days, {FORECAST_HORIZON_DAYS}-day purge")

    # Every artifact is QUEUED and written only once all models have trained
    # (flush_artifacts), so outputs/05_models/ only ever holds one
    # self-consistent generation.
    artifacts = [
        (outdir / "05_imputer.pkl", lambda p: joblib.dump(imputer, p)),
        (outdir / "05_feature_columns.json", lambda p: _write_json(p, {
            "feature_columns": feature_order, "base_columns": base_cols,
            "nan_indicator_source_columns": nan_cols, "layout": "wide (see scripts/common.py)"})),
    ]
    split_summary = {
        "train_rows": int(len(train)), "val_rows": int(len(val)), "test_rows": int(len(test)),
        "rows_are": "(cell, origin day); x7 horizon_day examples each",
        "train_date_range": [str(train["day"].min()), str(train["day"].max())],
        "val_date_range": [str(val["day"].min()), str(val["day"].max())],
        "test_date_range": [str(test["day"].min()), str(test["day"].max())],
        "train_positive_rate": float(train[common.TARGET_COLS].to_numpy().mean()),
        "val_positive_rate": float(val[common.TARGET_COLS].to_numpy().mean()),
        "test_positive_rate": float(test[common.TARGET_COLS].to_numpy().mean()),
        "purge_gap_days": FORECAST_HORIZON_DAYS,
        "cv": f"{args.cv_splits} purged expanding-window day folds",
        "training_examples": int(len(Xtr)), "training_positive_examples": int(ytr.sum()),
        "neg_rate": args.neg_rate,
    }
    artifacts.append((outdir / "05_split_summary.json", lambda p: _write_json(p, split_summary)))

    timings, trained = {}, set()

    # ---------------------------------------------------------------- model 1
    if "adaboost_dt" not in skip:
        base_dt = DecisionTreeClassifier(random_state=RANDOM_SEED, class_weight="balanced")
        ada_dt = AdaBoostClassifier(estimator=base_dt, learning_rate=0.6, random_state=RANDOM_SEED)
        grid_dt = {"estimator__max_depth": [2, 5, 7], "n_estimators": [200, 300, 400, 500, 600]}
        gs_dt, timings["adaboost_dt"] = run_gridsearch("adaboost_dt", ada_dt, grid_dt, Xtr, ytr, wtr, folds)
        cal_dt = calibrate_on_val(gs_dt.best_estimator_, val, prep)
        trained.add("adaboost_dt")
        artifacts += [
            (outdir / "05_model_adaboost_dt.pkl", lambda p: joblib.dump(gs_dt.best_estimator_, p)),
            (outdir / "05_adaboost_dt_best_params.json", lambda p: _write_json(
                p, {"best_params": gs_dt.best_params_, "best_cv_roc_auc": gs_dt.best_score_,
                    "fixed_params": {"learning_rate": 0.6, "algorithm": "SAMME (only option in sklearn>=1.6)"}})),
            (outdir / "05_adaboost_dt_cv_results.csv",
             lambda p: pd.DataFrame(gs_dt.cv_results_).to_csv(p, index=False)),
            (outdir / "05_calibrator_adaboost_dt.json", lambda p: _write_json(p, cal_dt)),
        ]

    # ---------------------------------------------------------------- model 2
    if "adaboost_rf" not in skip:
        base_rf = RandomForestClassifier(n_estimators=15, max_depth=4, class_weight="balanced",
                                          random_state=RANDOM_SEED, n_jobs=1)
        ada_rf = AdaBoostClassifier(estimator=base_rf, random_state=RANDOM_SEED)
        grid_rf = {"n_estimators": [200, 700], "estimator__max_features": ["sqrt", "log2"]}
        gs_rf, timings["adaboost_rf"] = run_gridsearch("adaboost_rf", ada_rf, grid_rf, Xtr, ytr, wtr, folds)
        cal_rf = calibrate_on_val(gs_rf.best_estimator_, val, prep)
        trained.add("adaboost_rf")
        artifacts += [
            (outdir / "05_model_adaboost_rf.pkl", lambda p: joblib.dump(gs_rf.best_estimator_, p)),
            (outdir / "05_adaboost_rf_best_params.json", lambda p: _write_json(
                p, {"best_params": gs_rf.best_params_, "best_cv_roc_auc": gs_rf.best_score_,
                    "fixed_params": {"inner_rf_n_estimators": 15, "inner_rf_max_depth": 4,
                                     "reason": "see module docstring: compute-budget choice"}})),
            (outdir / "05_adaboost_rf_cv_results.csv",
             lambda p: pd.DataFrame(gs_rf.cv_results_).to_csv(p, index=False)),
            (outdir / "05_calibrator_adaboost_rf.json", lambda p: _write_json(p, cal_rf)),
        ]

    # ---------------------------------------------------------------- model 3
    if "xgboost" not in skip:
        # counter-weighted, then calibrated (see module docstring)
        spw = float(wtr[ytr == 0].sum() / max(wtr[ytr == 1].sum(), 1))
        fixed = dict(objective="binary:logistic", booster="gbtree", eval_metric="auc", tree_method="hist",
                     early_stopping_rounds=50, random_state=RANDOM_SEED, scale_pos_weight=spw, n_jobs=-1)
        if args.xgb_params:
            with open(args.xgb_params, encoding="utf-8") as f:
                bp = json.load(f)["best_params"]
            grid_xgb = {k: [v] for k, v in bp.items()}
        else:
            grid_xgb = {"n_estimators": [2000], "max_depth": [4, 6, 8], "learning_rate": [0.01, 0.03, 0.1]}
        model_xgb, results_xgb, best_params_xgb, timings["xgboost"] = train_xgboost(
            Xtr, ytr, wtr, folds, Xva, yva, wva, grid_xgb, fixed)
        cal_xgb = calibrate_on_val(model_xgb, val, prep)
        trained.add("xgboost")
        artifacts += [
            (outdir / "05_model_xgboost.pkl", lambda p: joblib.dump(model_xgb, p)),
            (outdir / "05_xgboost_best_params.json", lambda p: _write_json(
                p, {"best_params": best_params_xgb,
                    "best_iteration": int(model_xgb.best_iteration) if model_xgb.best_iteration is not None else None,
                    "fixed_params": fixed, "scale_pos_weight": fixed["scale_pos_weight"],
                    "search": "fixed (--xgb-params)" if args.xgb_params else "grid"})),
            (outdir / "05_xgboost_cv_results.csv", lambda p: pd.DataFrame(results_xgb).to_csv(p, index=False)),
            (outdir / "05_calibrator_xgboost.json", lambda p: _write_json(p, cal_xgb)),
        ]

    manifest_path = outdir / "05_model_manifest.json"
    manifest = {}
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    manifest = quarantine_stale_models(outdir, manifest, fingerprint, trained)
    for key in trained:
        manifest[key] = {"data_fingerprint": fingerprint, "trained_at": pd.Timestamp.now(tz="UTC").isoformat()}
    artifacts.append((manifest_path, lambda p: _write_json(p, manifest)))

    timings_path = outdir / "05_training_timings.json"
    if timings_path.exists():
        with open(timings_path, encoding="utf-8") as f:
            timings = {**{k: v for k, v in json.load(f).items() if k in manifest}, **timings}
    artifacts.append((timings_path, lambda p: _write_json(p, timings)))
    flush_artifacts(artifacts)
    print(f"\nAll done. Timings (seconds): {timings}")


if __name__ == "__main__":
    main()
