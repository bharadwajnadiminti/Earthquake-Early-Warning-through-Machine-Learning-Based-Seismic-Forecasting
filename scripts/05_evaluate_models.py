#!/usr/bin/env python3
"""
05_evaluate_models.py

Evaluates the three tuned models from stage 04 on the held-out, never-seen
TEST split (chronologically after train and val, with the same 7-day purge
gap applied in stage 04), and picks a best model.

Models: every model in outputs/04_models/04_model_registry.json (boosted
trees, AdaBoost, neural nets), predicted through scripts/model_registry.py
- the same code path stage 06 and the web app use.

BEST MODEL: the model with the lowest calibrated log-loss on the
validation hold-out (recorded by stage 04). The test split is reported for
every model but is NOT used to choose one - picking the model with the best
test score would make that test score optimistic.

Probabilities: each model's raw score is passed through its validation-fit
calibration map (outputs/04_models/04_calibrator_<name>.json, see
scripts/calibration.py) and every metric below is computed on the
CALIBRATED probability. The uncalibrated scores are still scored and saved
(05_calibration_effect.csv, and an "uncalibrated" entry per model in
05_evaluation_metrics.json) so the effect of calibration is visible.

For each model: ROC-AUC, PR-AUC (average precision), precision/recall/F1
(at threshold 0.5, and at the threshold that maximizes F1 on the test set,
reported separately and clearly labeled), a confusion matrix, and a
calibration curve (+ Brier score). All three are compared in one table.
ROC curves, PR curves, and feature-importance plots are saved as PNG.

Rows: every (cell, origin day) of the TEST split (forecast_data.split_masks) x
every horizon_day 1..7 - the wide stage-03 matrix is expanded per horizon
exactly as in training (scripts/forecast_data.py), so each test example is scored
once per horizon_day.

Input:  ../outputs/03_features/03_feature_matrix.parquet
        ../outputs/04_models/04_model_*.pkl, 04_imputer.pkl, 04_feature_columns.json
Output: ../outputs/05_metrics/05_evaluation_metrics.json
        ../outputs/05_metrics/05_evaluation_metrics.csv   (comparison table)
        ../outputs/05_metrics/05_roc_curves.png
        ../outputs/05_metrics/05_pr_curves.png
        ../outputs/05_metrics/05_confusion_matrices.png
        ../outputs/05_metrics/05_calibration_curves.png
        ../outputs/05_metrics/05_feature_importance_<model>.png
        ../outputs/05_metrics/05_best_model.json
        ../outputs/05_metrics/05_metrics_by_horizon.csv   (per-horizon_day roc_auc/pr_auc/mean predicted risk)
        ../outputs/05_metrics/05_risk_by_horizon.png      (mean predicted risk vs. horizon_day, all 3 models)
        ../outputs/05_metrics/05_baseline_metrics.json    (reference forecasts, see baselines.py)
        ../outputs/05_metrics/05_skill_vs_baselines.csv   (each model scored relative to each baseline)
        ../outputs/05_metrics/05_bootstrap_ci.csv        (95% week-block bootstrap CIs, incl. difference to ETAS)

BASELINES: a test ROC-AUC on its own does not show forecasting skill here,
because knowing which cells are seismically active already ranks rows well.
So the same test rows are also scored for three reference forecasts fit on
the train split only (cell base rate, recent-activity persistence, and a
simplified ETAS/Omori-Utsu model - see scripts/baselines.py), and every
model is reported relative to them: Brier skill score, information gain
(log-likelihood) per row and per positive event, and PR-AUC lift.
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)

import baselines
import metrics
import calibration
import forecast_data
import model_registry

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
sns.set_theme(style="whitegrid")

FORECAST_HORIZON_DAYS = forecast_data.FORECAST_HORIZON_DAYS
BASELINE_TRAIN_ORIGIN_FRAC = 0.4   # share of train (cell, day) origins used to fit the baselines (memory)
N_BOOT = 200                       # week-block bootstrap resamples (see "uncertainty" below)
PERSISTENCE_COLS = [f"rolling_max_mag_{w}d" for w in baselines.PersistenceBaseline.WINDOWS]

COLORS = {"AdaBoost + Decision Tree": "#4C72B0", "AdaBoost + Random Forest": "#DD8452", "XGBoost": "#55A868",
          "LightGBM": "#2CA02C", "Neural net: MLP": "#8172B3", "Neural net: 1D-CNN": "#9467BD",
          "Neural net: GRU": "#E377C2", "Neural net: LSTM": "#BCBD22", "Neural net: Bi-LSTM": "#17BECF",
          baselines.CellRateBaseline.name: "#8C8C8C", baselines.PersistenceBaseline.name: "#937860",
          baselines.EtasBaseline.name: "#C44E52"}


def main():
    p = argparse.ArgumentParser(description="Evaluate every registered model on the test split (stage 05).")
    p.add_argument("--features", type=str, default=forecast_data.FEATURE_MATRIX_PATH)
    p.add_argument("--models-dir", type=str, default="../outputs/04_models")
    p.add_argument("--outdir", type=str, default="../outputs/05_metrics")
    p.add_argument("--catalog", type=str, default="../outputs/02_processed/02_cleaned_catalog.csv",
                   help="Cleaned catalog (stage 02), needed by the ETAS baseline.")
    p.add_argument("--mag-threshold", type=float, default=4.5)
    p.add_argument("--sequences", type=str, default=model_registry.SEQUENCES_PATH)
    args = p.parse_args()

    models_dir = Path(args.models_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading the test split of {args.features} ...")
    test = forecast_data.load_matrix(args.features, start=forecast_data.VAL_END + pd.Timedelta(days=1))
    test = test[forecast_data.split_masks(test["day"])[2]].reset_index(drop=True)
    test_long = forecast_data.long_frame(test, extra_cols=PERSISTENCE_COLS)
    yte = test_long["target"].to_numpy()
    print(f"Test split: {len(test):,} (cell, origin day) rows x {len(forecast_data.HORIZONS)} horizons = "
          f"{len(yte):,} examples, {test['day'].min().date()} -> {test['day'].max().date()}, "
          f"positive rate={yte.mean():.4f}")

    with open(models_dir / "04_feature_columns.json", encoding="utf-8") as f:
        feat_info = json.load(f)
    feature_cols = feat_info["feature_columns"]
    base_cols = feat_info["base_columns"]
    nan_source_cols = feat_info["nan_indicator_source_columns"]
    imputer = joblib.load(models_dir / "04_imputer.pkl")
    prep = (base_cols, nan_source_cols, imputer, feature_cols)

    results = {}
    roc_data, pr_data, cal_data, raw_cal_data = {}, {}, {}, {}
    proba_by_model = {}
    calibration_rows = []
    h_te = test_long["horizon_day"].to_numpy()

    registry = model_registry.read_registry(models_dir)
    seq_store = None
    if any(e["kind"] == "multihorizon_nn" for e in registry.values()):
        import deep_models
        seq_store = deep_models.SequenceStore(args.sequences)
    raw_wide_by_model = {}
    for key, entry in registry.items():
        name = entry["display_name"]
        model = model_registry.load_model(models_dir, entry)
        cal = model_registry.load_calibrator(models_dir, entry)
        raw_w = model_registry.predict_cumulative(entry, model, test, prep, seq_store)
        raw_wide_by_model[name] = raw_w
        raw = forecast_data.flatten_wide(raw_w)
        proba = calibration.apply(cal, raw, h_te)
        proba_by_model[name] = proba
        raw_metrics = metrics.probabilistic_metrics(yte, raw)
        cal_metrics = metrics.probabilistic_metrics(yte, proba)
        calibration_rows.append({"model": name, "calibrator": cal["method"] if cal else "none",
                                 **{f"raw_{k}": raw_metrics[k] for k in ("roc_auc", "pr_auc", "brier", "log_loss", "mean_predicted")},
                                 **{f"cal_{k}": cal_metrics[k] for k in ("roc_auc", "pr_auc", "brier", "log_loss", "mean_predicted")},
                                 "positive_rate": cal_metrics["positive_rate"]})
        raw_frac, raw_mean = calibration_curve(yte, raw, n_bins=10, strategy="quantile")
        raw_cal_data[name] = (raw_mean, raw_frac)
        pred_05 = (proba >= 0.5).astype(int)

        fpr, tpr, _ = roc_curve(yte, proba)
        precision_arr, recall_arr, pr_thresh = precision_recall_curve(yte, proba)
        f1_by_thresh = 2 * precision_arr * recall_arr / (precision_arr + recall_arr + 1e-12)
        best_f1_idx = np.nanargmax(f1_by_thresh)
        best_f1_thresh = pr_thresh[min(best_f1_idx, len(pr_thresh) - 1)]
        pred_bestf1 = (proba >= best_f1_thresh).astype(int)

        cm = confusion_matrix(yte, pred_05)
        frac_pos, mean_pred = calibration_curve(yte, proba, n_bins=10, strategy="quantile")

        model_metrics = {
            "roc_auc": float(roc_auc_score(yte, proba)),
            "pr_auc": float(average_precision_score(yte, proba)),
            "precision_at_0.5": float(precision_score(yte, pred_05, zero_division=0)),
            "recall_at_0.5": float(recall_score(yte, pred_05, zero_division=0)),
            "f1_at_0.5": float(f1_score(yte, pred_05, zero_division=0)),
            "best_f1_threshold": float(best_f1_thresh),
            "precision_at_best_f1": float(precision_score(yte, pred_bestf1, zero_division=0)),
            "recall_at_best_f1": float(recall_score(yte, pred_bestf1, zero_division=0)),
            "f1_at_best_f1_threshold": float(f1_score(yte, pred_bestf1, zero_division=0)),
            "brier_score": float(brier_score_loss(yte, proba)),
            "log_loss": float(log_loss(yte, np.clip(proba, metrics.EPS, 1 - metrics.EPS))),
            "confusion_matrix_at_0.5": cm.tolist(),  # [[TN, FP], [FN, TP]]
            "n_test": int(len(yte)),
            "n_positive_test": int(yte.sum()),
            "calibrator": cal["method"] if cal else None,
            "registry_key": key, "family": entry["family"], "horizon_kind": entry["kind"],
            "val_log_loss": entry["val_log_loss"],
            "uncalibrated": {k: raw_metrics[k] for k in ("roc_auc", "pr_auc", "brier", "log_loss", "mean_predicted")},
        }
        results[name] = model_metrics
        roc_data[name] = (fpr, tpr)
        pr_data[name] = (recall_arr, precision_arr)
        cal_data[name] = (mean_pred, frac_pos)

        print(f"\n{name}: ROC-AUC={model_metrics['roc_auc']:.4f}  PR-AUC={model_metrics['pr_auc']:.4f}  "
              f"F1@0.5={model_metrics['f1_at_0.5']:.4f}  Brier={model_metrics['brier_score']:.4f}  "
              f"LogLoss={model_metrics['log_loss']:.4f}")
        print(f"  Confusion matrix @0.5 [[TN,FP],[FN,TP]]: {cm.tolist()}")

        # feature importance
        try:
            if hasattr(model, "feature_importances_"):
                importances = np.asarray(model.feature_importances_, dtype=float)
                importances = importances / max(importances.sum(), 1e-12)
            else:
                importances = None
            if importances is not None:
                fi = pd.Series(importances, index=feature_cols).sort_values(ascending=False).head(15)
                fig, ax = plt.subplots(figsize=(7, 6))
                sns.barplot(x=fi.values, y=fi.index, ax=ax, color=COLORS.get(name, "#4C72B0"))
                ax.set_title(f"Top 15 Feature Importances — {name}")
                ax.set_xlabel("Importance")
                ax.set_ylabel("Feature")
                fig.tight_layout()
                safe_name = name.lower().replace(" ", "_").replace("+", "").replace("__", "_")
                fig.savefig(outdir / f"05_feature_importance_{safe_name}.png", dpi=150)
                plt.close(fig)
        except Exception as e:
            print(f"  (feature importance plot skipped: {e})")

    calib_df = pd.DataFrame(calibration_rows)
    calib_df.to_csv(outdir / "05_calibration_effect.csv", index=False)
    print("\n=== Calibration effect (raw score vs validation-fit calibrated probability) ===")
    print(calib_df.round(4).to_string(index=False))

    # --- comparison table -----------------------------------------------------
    comp_rows = []
    for name, m in results.items():
        comp_rows.append({
            "model": name, "family": m["family"], "horizon_kind": m["horizon_kind"],
            "val_log_loss": m["val_log_loss"], "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
            "precision@0.5": m["precision_at_0.5"], "recall@0.5": m["recall_at_0.5"],
            "f1@0.5": m["f1_at_0.5"], "f1@best_thresh": m["f1_at_best_f1_threshold"],
            "brier_score": m["brier_score"], "log_loss": m["log_loss"],
        })
    comp_df = pd.DataFrame(comp_rows).sort_values("val_log_loss")
    comp_df.to_csv(outdir / "05_evaluation_metrics.csv", index=False)
    print("\n=== Model comparison (sorted by VALIDATION log-loss - the selection criterion) ===")
    print(comp_df.to_string(index=False))

    with open(outdir / "05_evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # --- best model selection --------------------------------------------------
    best_name = comp_df.iloc[0]["model"]
    best_metrics = results[best_name]
    runner_up = comp_df.iloc[1] if len(comp_df) > 1 else None
    justification = (
        f"{best_name} selected as best model: lowest calibrated log-loss on the validation hold-out "
        f"({best_metrics['val_log_loss']:.5f}). Log-loss is a proper scoring rule, so it rewards "
        f"probabilities that are both well ranked and well calibrated - what the dashboard shows. The "
        f"choice is made on validation data only; on the test split it scored ROC-AUC "
        f"{best_metrics['roc_auc']:.4f}, PR-AUC {best_metrics['pr_auc']:.4f}, log-loss "
        f"{best_metrics['log_loss']:.5f}."
    )
    if runner_up is not None:
        justification += (
            f" Runner-up: {runner_up['model']} (validation log-loss {runner_up['val_log_loss']:.5f}).")
    best_model_report = {
        "best_model": best_name,
        "best_model_key": best_metrics["registry_key"],
        "justification": justification,
        "metrics": best_metrics,
        "comparison_table": comp_rows,
    }
    with open(outdir / "05_best_model.json", "w", encoding="utf-8") as f:
        json.dump(best_model_report, f, indent=2)
    print(f"\nBest model: {best_name}")
    print(justification)

    # --- baselines + skill ----------------------------------------------------------
    train = forecast_data.load_matrix(args.features, columns=["day", "cell_lat", "cell_lon", *PERSISTENCE_COLS,
                                                        *forecast_data.TARGET_COLS], end=forecast_data.TRAIN_END)
    train = train[forecast_data.split_masks(train["day"])[0]]
    train = train.sample(frac=BASELINE_TRAIN_ORIGIN_FRAC, random_state=RANDOM_SEED).sort_values("day")
    train_long = forecast_data.long_frame(train, extra_cols=PERSISTENCE_COLS)
    del train
    print(f"\nFitting baselines on {len(train_long):,} train examples ({BASELINE_TRAIN_ORIGIN_FRAC:.0%} of train "
          f"origins) - see baselines.py ...")
    catalog = pd.read_csv(args.catalog, usecols=["time", "latitude", "longitude", "mag"])
    catalog["time"] = pd.to_datetime(catalog["time"], format="mixed", utc=True)
    grid_rows = pd.concat([train_long[["day", "cell_lat", "cell_lon"]], test_long[["day", "cell_lat", "cell_lon"]]])
    fitted = baselines.fit_all_baselines(train_long, grid_rows, catalog, args.mag_threshold, FORECAST_HORIZON_DAYS)
    del catalog, grid_rows, train_long
    baseline_metrics, baseline_params = {}, {}
    for bname, b in fitted.items():
        bp = b.predict(test_long)
        proba_by_model[bname] = bp
        baseline_metrics[bname] = metrics.probabilistic_metrics(yte, bp)
        baseline_params[bname] = getattr(b, "params", None)
        fpr, tpr, _ = roc_curve(yte, bp)
        precision_arr, recall_arr, _ = precision_recall_curve(yte, bp)
        roc_data[bname] = (fpr, tpr)
        pr_data[bname] = (recall_arr, precision_arr)
        m = baseline_metrics[bname]
        print(f"  {bname}: ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  "
              f"Brier={m['brier']:.4f}  LogLoss={m['log_loss']:.4f}")
    with open(outdir / "05_baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": baseline_metrics, "fitted_params": baseline_params}, f, indent=2)

    skill_rows = []
    for name in results:
        mm = metrics.probabilistic_metrics(yte, proba_by_model[name])
        for bname, bm in baseline_metrics.items():
            skill_rows.append({"model": name, "reference": bname, **metrics.skill_vs_reference(mm, bm)})
    skill_df = pd.DataFrame(skill_rows)
    skill_df.to_csv(outdir / "05_skill_vs_baselines.csv", index=False)
    print("\n=== Skill relative to baselines (BSS>0 / info gain>0 = better than the reference) ===")
    print(skill_df.round(4).to_string(index=False))

    # --- uncertainty: week-block bootstrap ------------------------------------------
    # Rows in the same week share earthquake sequences, so whole weeks are
    # resampled (metrics.block_bootstrap). Differences are taken against the
    # ETAS baseline: an interval that excludes 0 is skill the test period
    # actually supports, not noise.
    print(f"\nWeek-block bootstrap ({N_BOOT} resamples) ...")
    ci_df = metrics.block_bootstrap(yte, proba_by_model, metrics.week_blocks(test_long["day"]),
                                    reference=baselines.EtasBaseline.name, n_boot=N_BOOT, seed=RANDOM_SEED)
    ci_df.to_csv(outdir / "05_bootstrap_ci.csv", index=False)
    show = ci_df[ci_df["metric"].isin(["log_loss_minus_ref", "brier_minus_ref", "pr_auc_minus_ref"])]
    print("Difference to ETAS (log-loss/Brier < 0 = better, PR-AUC > 0 = better), 95% CI:")
    print(show.round(5).to_string(index=False))

    # --- per-horizon-day breakdown ----------------------------------------------
    # Direct evidence that the multi-horizon target (stage 03) actually fixed
    # the "forecast looks the same at every day-ahead" problem: if it worked,
    # mean predicted risk should climb monotonically with horizon_day (longer
    # window = more chances for an event), and should differ visibly between
    # e.g. horizon_day=1 and horizon_day=7 rather than being flat.
    horizon_vals = h_te
    horizon_rows = []
    for name, proba in proba_by_model.items():
        for h in sorted(np.unique(horizon_vals)):
            mask = horizon_vals == h
            y_h, p_h = yte[mask], proba[mask]
            row = {
                "model": name, "horizon_day": int(h), "n": int(mask.sum()),
                "positive_rate": float(y_h.mean()), "mean_predicted_proba": float(p_h.mean()),
                "roc_auc": float(roc_auc_score(y_h, p_h)) if len(np.unique(y_h)) > 1 else None,
                "pr_auc": float(average_precision_score(y_h, p_h)) if len(np.unique(y_h)) > 1 else None,
                "brier": float(brier_score_loss(y_h, p_h)),
                "log_loss": float(log_loss(y_h, np.clip(p_h, metrics.EPS, 1 - metrics.EPS), labels=[0, 1])),
            }
            horizon_rows.append(row)
    horizon_df = pd.DataFrame(horizon_rows)
    horizon_df.to_csv(outdir / "05_metrics_by_horizon.csv", index=False)
    print("\n=== Per-horizon-day breakdown (evidence the horizon signal is genuinely learned) ===")
    print(horizon_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 5))
    for name in proba_by_model:
        sub = horizon_df[horizon_df["model"] == name]
        if len(sub):
            ax.plot(sub["horizon_day"], sub["mean_predicted_proba"], marker="o", label=name,
                    color=COLORS.get(name), ls="--" if name.startswith("Baseline") else "-")
    hs = sorted(np.unique(horizon_vals))
    ax.plot(hs, [yte[horizon_vals == h].mean() for h in hs], marker="x", color="black",
            label="Actual positive rate")
    ax.set_xlabel("Forecast horizon (days ahead)")
    ax.set_ylabel("Mean predicted P(event by this horizon) — test set")
    ax.set_title("Predicted risk vs. forecast horizon\n(rising, non-flat curve = day-by-day variation works)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "05_risk_by_horizon.png", dpi=150)
    plt.close(fig)
    print(f"Per-horizon breakdown written to: {outdir / '05_metrics_by_horizon.csv'}, "
          f"{outdir / '05_risk_by_horizon.png'}")

    # --- plots ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (fpr, tpr) in roc_data.items():
        auc = results[name]["roc_auc"] if name in results else baseline_metrics[name]["roc_auc"]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=COLORS.get(name),
                ls="--" if name in baseline_metrics else "-")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Test Set")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "05_roc_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    base_rate = yte.mean()
    for name, (recall_arr, precision_arr) in pr_data.items():
        ap = results[name]["pr_auc"] if name in results else baseline_metrics[name]["pr_auc"]
        ax.plot(recall_arr, precision_arr, label=f"{name} (AP={ap:.3f})", color=COLORS.get(name),
                ls="--" if name in baseline_metrics else "-")
    ax.axhline(base_rate, linestyle="--", color="grey", label=f"Chance (base rate={base_rate:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Test Set")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "05_pr_curves.png", dpi=150)
    plt.close(fig)

    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5))
    if n_models == 1:
        axes = [axes]
    for ax, (name, m) in zip(axes, results.items()):
        cm = np.array(m["confusion_matrix_at_0.5"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        ax.set_title(name)
    fig.suptitle("Confusion Matrices @ threshold=0.5 — Test Set")
    fig.tight_layout()
    fig.savefig(outdir / "05_confusion_matrices.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, data, title in ((axes[0], raw_cal_data, "Uncalibrated model output"),
                            (axes[1], cal_data, "After validation-fit calibration")):
        for name, (mean_pred, frac_pos) in data.items():
            if data is cal_data:
                label = f"{name} (Brier={results[name]['brier_score']:.4f})"
            else:
                label = f"{name} (Brier={results[name]['uncalibrated']['brier']:.4f})"
            ax.plot(mean_pred, frac_pos, marker="o", label=label, color=COLORS.get(name))
        lim = max(max(m.max() for m, _ in data.values()), max(f.max() for _, f in data.values())) * 1.05
        ax.plot([0, lim], [0, lim], linestyle="--", color="grey", label="Perfectly calibrated")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.set_title(f"{title} — test set, 10 quantile bins", fontsize=10)
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "05_calibration_curves.png", dpi=150)
    plt.close(fig)

    print(f"\nAll evaluation artifacts written to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
