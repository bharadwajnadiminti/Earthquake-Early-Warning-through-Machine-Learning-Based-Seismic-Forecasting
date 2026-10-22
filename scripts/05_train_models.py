#!/usr/bin/env python3
"""
05_train_models.py

Trains and calibrates every candidate model on the chronological train
split and registers them in outputs/05_models/05_model_registry.json
(read by stages 06, 09 and the web app through scripts/model_registry.py).

--------------------------------------------------------------------------
MODELS
--------------------------------------------------------------------------
1. XGBoost and 2. LightGBM - randomised search (scripts/model_search.py)
   over hyperparameters AND horizon handling:
     cumulative       P(event by day h) learned directly, horizon_day a feature
     cumulative_mono  same + monotone constraint on horizon_day
     hazard           discrete-time hazard, composed into P(by day h)
   Every trial is scored by log-loss (with PR-AUC reported) on the
   cumulative 7-horizon target of a purged, later slice of the TRAINING
   period; validation and test are not used for the choice. The best
   configuration per library is refit on all training examples with early
   stopping (log-loss) on the validation split.
   (The proposal's centre point, XGBoost max_depth=6 / eta=0.03, lies
   inside the searched ranges.)
3. AdaBoost + Decision Tree and 4. AdaBoost + Random Forest - the
   proposal's models, with the hyperparameters their earlier full grid
   searches chose (DT: max_depth 5, 200 rounds, learning_rate 0.6; RF:
   200 rounds, max_features sqrt, inner forest 15 trees of depth 4),
   refit once on a random ADABOOST_SAMPLE_FRAC of the training examples.
   Their grid search took ~52 h (DT) on this machine and is not repeated
   for every feature change; the subsampling is the documented trade-off.
   SAMME is the only algorithm sklearn >= 1.6 implements (the deck's
   algorithm='SAMME' is met automatically).
5-9. Neural networks (scripts/deep_models.py, Keras/TensorFlow): MLP,
   1D-CNN, GRU, LSTM and Bi-LSTM, each with the same tabular branch and a
   monotone 7-horizon hazard head, the sequence models reading each cell's
   last 30 days of daily activity. Early stopping on validation loss.

--------------------------------------------------------------------------
CLASS IMBALANCE AND CALIBRATION
--------------------------------------------------------------------------
Class weighting is a searched option for XGBoost/LightGBM (scale_pos_weight
= negatives/positives, or none - step 2 found weighting better for the
old XGBoost, outputs/experiments/step2_unweighted_xgboost/, so it is now
decided by the search rather than assumed); AdaBoost keeps
class_weight='balanced' from its earlier grid search. Every
model then gets a calibration map fit on the validation split
(scripts/calibration.py); models that are monotone in horizon_day by
construction only get monotone-safe maps. Each model's `val_log_loss` in
the registry is its calibrated log-loss on the later half of validation
(after fitting the map on the earlier half) - the number used to pick the
best model, so test results never influence the choice.

--------------------------------------------------------------------------
SPLIT / LEAKAGE CONTROL
--------------------------------------------------------------------------
Fixed-date chronological split (common.split_masks) with 7-day purges;
imputer fit on the train split only; feature leakage checked in stage 04
(every feature is causal). Models trained on different data are moved to
outputs/05_models/superseded/ so nothing stale is ever presented.

Input:  ../outputs/04_features/04_feature_matrix.parquet, 04_daily_sequences.npz
Output: ../outputs/05_models/05_model_registry.json
        ../outputs/05_models/05_model_<key>.pkl | .keras (+ _prep.json)
        ../outputs/05_models/05_calibrator_<key>.json
        ../outputs/05_models/05_search_results.csv, 05_<key>_params.json
        ../outputs/05_models/05_imputer.pkl, 05_feature_columns.json, 05_split_summary.json
"""

import argparse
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
from sklearn.tree import DecisionTreeClassifier

import calibration
import common
import model_registry
import model_search

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

SEARCH_TRIALS = 18                 # per library (6 per horizon kind)
ADABOOST_SAMPLE_FRAC = 0.25
NEURAL_ARCHS = ["mlp", "cnn", "gru", "lstm", "bilstm"]
DISPLAY = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "adaboost_dt": "AdaBoost + Decision Tree",
           "adaboost_rf": "AdaBoost + Random Forest", "nn_mlp": "Neural net: MLP", "nn_cnn": "Neural net: 1D-CNN",
           "nn_gru": "Neural net: GRU", "nn_lstm": "Neural net: LSTM", "nn_bilstm": "Neural net: Bi-LSTM"}
ALL_KEYS = list(DISPLAY)


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def calibrate(raw_val, val, kind):
    y = val[common.TARGET_COLS].to_numpy()
    h = np.broadcast_to(np.asarray(common.HORIZONS), y.shape)
    d = np.broadcast_to(val["day"].to_numpy()[:, None], y.shape)
    methods = calibration.METHODS if kind == "cumulative" else calibration.MONOTONE_SAFE
    cal = calibration.fit_calibrator(raw_val.ravel(), y.ravel(), h.ravel(), d.ravel(), methods=methods)
    sel = cal["selection"]
    score = sel["holdout_log_loss"][sel["chosen"]]
    print(f"    calibrator={sel['chosen']} (allowed {list(methods)}); validation hold-out log-loss "
          + ", ".join(f"{m}={v:.5f}" for m, v in sel["holdout_log_loss"].items()))
    return cal, float(score)


def main():
    p = argparse.ArgumentParser(description="Train, calibrate and register all models (stage 05).")
    p.add_argument("--input", type=str, default=common.FEATURE_MATRIX_PATH)
    p.add_argument("--sequences", type=str, default=model_registry.SEQUENCES_PATH)
    p.add_argument("--outdir", type=str, default="../outputs/05_models")
    p.add_argument("--skip", type=str, default="",
                   help=f"Comma-separated keys to skip (any of {ALL_KEYS}; 'nn' skips all neural nets).")
    p.add_argument("--search-trials", type=int, default=SEARCH_TRIALS)
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    if "nn" in skip:
        skip |= {f"nn_{a}" for a in NEURAL_ARCHS}

    df = common.load_matrix(args.input)
    print(f"Loaded {len(df):,} (cell, origin day) rows, {df['day'].min().date()} -> {df['day'].max().date()}")
    tr_m, va_m, te_m = common.split_masks(df["day"])
    train, val, test = df[tr_m].reset_index(drop=True), df[va_m].reset_index(drop=True), df[te_m]
    base_cols = common.base_feature_columns(df.columns)
    nan_cols = [c for c in base_cols if df[c].isna().any()]
    fingerprint = {"input": str(args.input), "rows": int(len(df)),
                   "day_range": [str(df["day"].min()), str(df["day"].max())], "base_columns": base_cols}
    for name, part in (("train", train), ("val", val), ("test", test)):
        print(f"  {name}: {len(part):,} rows, {part['day'].min().date()} -> {part['day'].max().date()}, "
              f"positive rate h1..h7 = {part[common.TARGET_COLS].mean().round(4).tolist()}")
    del df

    imputer = SimpleImputer(strategy="median").fit(train[base_cols])
    feature_order = ["horizon_day"] + base_cols + [f"{c}_missing" for c in nan_cols]
    prep = (base_cols, nan_cols, imputer, feature_order)
    print(f"{len(feature_order)} model inputs; missing-indicator + median imputation for {nan_cols}")

    artifacts = [
        (outdir / "05_imputer.pkl", lambda p: joblib.dump(imputer, p)),
        (outdir / "05_feature_columns.json", lambda p: _write_json(p, {
            "feature_columns": feature_order, "base_columns": base_cols,
            "nan_indicator_source_columns": nan_cols, "layout": "wide (see scripts/common.py)"})),
        (outdir / "05_split_summary.json", lambda p: _write_json(p, {
            "train_rows": int(len(train)), "val_rows": int(len(val)), "test_rows": int(len(test)),
            "rows_are": "(cell, origin day); x7 horizon_day examples each",
            "train_date_range": [str(train["day"].min()), str(train["day"].max())],
            "val_date_range": [str(val["day"].min()), str(val["day"].max())],
            "test_date_range": [str(test["day"].min()), str(test["day"].max())],
            "train_positive_rate": float(train[common.TARGET_COLS].to_numpy().mean()),
            "val_positive_rate": float(val[common.TARGET_COLS].to_numpy().mean()),
            "test_positive_rate": float(test[common.TARGET_COLS].to_numpy().mean()),
            "purge_gap_days": common.FORECAST_HORIZON_DAYS,
            "cv": f"model search: fit on the first {1 - model_search.SEARCH_HOLDOUT_FRAC:.0%} of train days, "
                  f"scored on the purged last {model_search.SEARCH_HOLDOUT_FRAC:.0%} (scripts/model_search.py)"})),
    ]
    registry, timings = {}, {}

    def register(key, entry, raw_val, model_writers, files):
        cal, score = calibrate(raw_val, val, entry["kind"])
        entry.update({"display_name": DISPLAY[key], "calibrator": f"05_calibrator_{key}.json",
                      "val_log_loss": score, "data_fingerprint": fingerprint,
                      "trained_at": pd.Timestamp.now(tz="UTC").isoformat()})
        registry[key] = entry
        artifacts.append((outdir / entry["calibrator"], lambda p: _write_json(p, cal)))
        for path, writer in zip(files, model_writers):
            artifacts.append((outdir / path, writer))

    # ---------------------------------------------------------- 1-2. boosted trees: search + refit
    libs = [lib for lib in ("xgboost", "lightgbm") if lib not in skip]
    if libs:
        t0 = time.time()
        results, best = model_search.random_search(train, prep, args.search_trials, neg_rate=1.0,
                                                   seed=RANDOM_SEED, libraries=libs)
        artifacts.append((outdir / "05_search_results.csv", lambda p: results.to_csv(p, index=False)))
        print(f"Search done in {time.time() - t0:.0f}s")
        for lib in libs:
            b = best[lib]
            print(f"\n=== {lib}: refit best trial (kind={b['kind']}, holdout log-loss {b['holdout_log_loss']:.5f}) ===")
            t1 = time.time()
            Xtr, ytr, wtr, _ = model_search.examples(b["kind"], train, prep, 1.0, RANDOM_SEED)
            Xva, yva, wva, _ = model_search.examples(b["kind"], val, prep, 1.0, RANDOM_SEED + 1)
            spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
            params = dict(b["params"])
            model = model_search.build_model(lib, params, b["kind"], feature_order, spw=spw)
            params = {k: v for k, v in params.items() if k != "weighted"}
            params["scale_pos_weight"] = spw if b["params"].get("weighted") else 1.0
            model = model_search.fit_model(model, lib, Xtr, ytr, wtr, Xva, yva, wva)
            timings[lib] = time.time() - t1
            print(f"  fitted on {len(ytr):,} examples, {model.best_n_} trees ({timings[lib]:.0f}s)")
            raw_val = common.predict_cumulative(model, "hazard" if b["kind"] == "hazard" else "cumulative", val, *prep)
            info = {"library": lib, "kind": b["kind"], "params": params, "n_estimators_used": model.best_n_,
                    "search_holdout_log_loss": b["holdout_log_loss"], "search_holdout_pr_auc": b["holdout_pr_auc"]}
            register(lib, {"family": "boosted_trees", "kind": b["kind"], "file": f"05_model_{lib}.pkl",
                           "prep_file": None, "params_file": f"05_{lib}_params.json"}, raw_val,
                     [lambda p, m=model: joblib.dump(m, p), lambda p, i=info: _write_json(p, i)],
                     [f"05_model_{lib}.pkl", f"05_{lib}_params.json"])

    # ---------------------------------------------------------- 3-4. AdaBoost, tuned params, subsample
    ada_specs = {
        "adaboost_dt": (lambda: AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RANDOM_SEED),
            n_estimators=200, learning_rate=0.6, random_state=RANDOM_SEED),
            {"estimator__max_depth": 5, "n_estimators": 200, "learning_rate": 0.6, "class_weight": "balanced"}),
        "adaboost_rf": (lambda: AdaBoostClassifier(
            estimator=RandomForestClassifier(n_estimators=15, max_depth=4, max_features="sqrt", class_weight="balanced",
                                             random_state=RANDOM_SEED, n_jobs=-1),
            n_estimators=200, random_state=RANDOM_SEED),
            {"n_estimators": 200, "estimator__max_features": "sqrt", "inner_rf": "15 trees, max_depth 4",
             "class_weight": "balanced"}),
    }
    ada_keys = [k for k in ada_specs if k not in skip]
    if ada_keys:
        Xtr, ytr, _, _ = common.training_rows(train, *prep)
        rng = np.random.default_rng(RANDOM_SEED)
        sub = rng.random(len(ytr)) < ADABOOST_SAMPLE_FRAC
        Xs, ys = Xtr[sub], ytr[sub]
        del Xtr
        for key in ada_keys:
            build, params = ada_specs[key]
            print(f"\n=== {key}: tuned params {params}, fit on {len(ys):,} examples "
                  f"({ADABOOST_SAMPLE_FRAC:.0%} sample) ===")
            t1 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = build().fit(Xs, ys)
            timings[key] = time.time() - t1
            print(f"  fitted in {timings[key]:.0f}s")
            raw_val = common.predict_cumulative(model, "cumulative", val, *prep)
            info = {"params": params, "sample_frac": ADABOOST_SAMPLE_FRAC, "fit_examples": int(len(ys)),
                    "params_source": "earlier full GridSearchCV (outputs/05_models/superseded/)"}
            register(key, {"family": "adaboost", "kind": "cumulative", "file": f"05_model_{key}.pkl",
                           "prep_file": None, "params_file": f"05_{key}_params.json"}, raw_val,
                     [lambda p, m=model: joblib.dump(m, p), lambda p, i=info: _write_json(p, i)],
                     [f"05_model_{key}.pkl", f"05_{key}_params.json"])

    # ---------------------------------------------------------- 5-9. neural networks
    nn_keys = [f"nn_{a}" for a in NEURAL_ARCHS if f"nn_{a}" not in skip]
    if nn_keys:
        import deep_models
        store = deep_models.SequenceStore(args.sequences)
        for key in nn_keys:
            arch = key[3:]
            print(f"\n=== {key}: Keras {arch} ===")
            t1 = time.time()
            net = deep_models.NeuralForecaster(arch=arch, seed=RANDOM_SEED).fit(
                train, val, base_cols, nan_cols, store if arch != "mlp" else None, verbose=0)
            timings[key] = time.time() - t1
            print(f"  {net.epochs_trained} epochs, best val BCE {net.best_val_loss:.5f} ({timings[key]:.0f}s)")
            raw_val = net.predict_cumulative(val, store if arch != "mlp" else None)
            register(key, {"family": "neural_net", "kind": "multihorizon_nn", "arch": arch,
                           "file": f"05_model_{key}.keras", "prep_file": f"05_model_{key}_prep.json",
                           "epochs_trained": net.epochs_trained},
                     raw_val, [lambda p, n=net, k=key: n.save(p, outdir / f"05_model_{k}_prep.json")],
                     [f"05_model_{key}.keras"])

    # ---------------------------------------------------------- registry, stale models, write
    reg_path = outdir / model_registry.REGISTRY_FILE
    old = model_registry.read_registry(outdir) if reg_path.exists() else {}
    for key, entry in old.items():
        if key not in registry and entry.get("data_fingerprint") == fingerprint:
            registry[key] = entry      # skipped this run but trained on the same data: keep
    keep_prefixes = tuple(f"05_model_{k}" for k in registry)
    stale = [f for f in outdir.glob("05_model_*") if f.is_file() and f.name != model_registry.REGISTRY_FILE
             and not any(f.name in (f"{pre}.pkl", f"{pre}.keras", f"{pre}_prep.json") for pre in keep_prefixes)]
    stale += [f for f in outdir.glob("05_calibrator_*.json") if f.stem[len("05_calibrator_"):] not in registry]
    stale += [outdir / n for n in ("05_xgboost_best_params.json", "05_xgboost_cv_results.csv") if (outdir / n).exists()]
    if stale:
        (outdir / "superseded").mkdir(exist_ok=True)
        for f in stale:
            shutil.move(str(f), str(outdir / "superseded" / f.name))
        print(f"\nMoved {len(stale)} artifacts of models not trained on the current data to superseded/: "
              f"{sorted(f.name for f in stale)}")
    best = model_registry.best_key(registry)
    artifacts.append((reg_path, lambda p: _write_json(p, registry)))
    artifacts.append((outdir / "05_training_timings.json", lambda p: _write_json(p, timings)))
    print(f"\nWriting {len(artifacts)} artifacts ...")
    for path, writer in artifacts:
        writer(path)
    print("\nValidation hold-out log-loss (calibrated) - lower is better:")
    for k in sorted(registry, key=lambda k: registry[k]["val_log_loss"]):
        print(f"  {registry[k]['display_name']:28s} {registry[k]['kind']:16s} {registry[k]['val_log_loss']:.5f}")
    print(f"Best model by validation log-loss: {registry[best]['display_name']}")
    print(f"Timings (s): { {k: round(v) for k, v in timings.items()} }")


if __name__ == "__main__":
    main()
