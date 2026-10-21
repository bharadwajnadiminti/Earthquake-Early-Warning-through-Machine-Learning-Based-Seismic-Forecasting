#!/usr/bin/env python3
"""
09_backtest.py

Walk-forward backtest: pick N random past cutoff dates, train on everything
knowable up to each cutoff, forecast the following FORECAST_HORIZON_DAYS,
and score those forecasts against what actually happened.

--------------------------------------------------------------------------
WHY THIS EXISTS (and what it adds over stage 06)
--------------------------------------------------------------------------
Stage 06 evaluates one fixed model on one held-out test block. This stage
instead re-fits the model from scratch at N independent points in time and
scores each one's next-7-day forecast against the real catalog - how the
model would actually be used operationally: "retrain on everything I know
today, forecast the coming week, see how it did".

Cutoffs are drawn from the TEST period only (after common.VAL_END), so
the hyperparameters reused below were chosen without seeing any cutoff's
future either.

--------------------------------------------------------------------------
LEAKAGE CONTROL (the whole point - read before changing anything)
--------------------------------------------------------------------------
For a cutoff date T, a (cell, day, horizon_day=h) example is only usable
for TRAINING if its label was already observable at T. The label covers
(day, day + h], so the condition is

    day + h <= T

applied per horizon (scripts/common.py's wide layout keeps one row per
(cell, day) with seven labels, so a row can be usable at h=2 but not yet at
h=7). This is asserted below, not just commented.

Features are safe by construction: every stage-04 feature is a trailing
window / expanding count / decayed sum over events at or before its own
row's day. Static per-cell quantities (active cells, Mc) use events up to
common.TRAIN_END, which is before every cutoff here.

The median imputer is re-fit on each cutoff's own training slice.

CALIBRATION (mirrors stage 05): the last CALIB_FRAC of each cutoff's
training days is held out as a calibration slice, with a
FORECAST_HORIZON_DAYS purge so no fit-example label overlaps it. The model
is fit on the earlier examples, scripts/calibration.py's calibrator on the
held-out slice, and the forecast is the calibrated probability.

FORECAST rows are `day == T` at horizon_day 1..FORECAST_HORIZON_DAYS. Their
labels are the ground truth for scoring - available to us only because T
is in the past.

--------------------------------------------------------------------------
HYPERPARAMETERS
--------------------------------------------------------------------------
Held fixed from stage 05 (05_xgboost_best_params.json: max_depth,
learning_rate, best_iteration as n_estimators, scale_pos_weight) and refit
at each origin - standard walk-forward practice; re-running the search per
cutoff would cost hours each. XGBoost only (stage 06's best model).

Input:  ../outputs/04_features/04_feature_matrix.parquet
        ../outputs/05_models/05_xgboost_best_params.json
Output: ../outputs/09_backtest/09_backtest_per_horizon.csv
        ../outputs/09_backtest/09_backtest_per_date.csv
        ../outputs/09_backtest/09_backtest_top_cells.csv
        ../outputs/09_backtest/09_backtest_summary.json
        ../outputs/09_backtest/09_backtest_reliability.png
        ../outputs/09_backtest/09_backtest_skill_by_horizon.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

import calibration
import common

RANDOM_SEED = 42
FORECAST_HORIZON_DAYS = common.FORECAST_HORIZON_DAYS
TOP_N_CELLS = 10          # "of the N riskiest cells, how many actually had an event"
CALIB_FRAC = 0.15         # tail of each cutoff's training days held out to fit the calibrator
NEG_RATE = 1.0            # negative downsampling for the per-cutoff fit (1 = none, as stage 05)


def usable_rows(wide, T, h):
    """Rows whose horizon-h label window has closed by T (day + h <= T)."""
    return wide[wide["day"] + pd.Timedelta(days=h) <= T]


def examples(wide, T, prep, neg_rate, rng):
    """Long training examples whose labels are observable at T, per horizon."""
    base_cols, nan_cols, imputer, feature_order = prep
    Xs, ys, ws, ds = [], [], [], []
    for h in common.HORIZONS:
        part = usable_rows(wide, T, h)
        y = part[f"target_h{h}"].to_numpy().astype(np.int8)
        keep = (y == 1) | (rng.random(len(y)) < neg_rate)
        part = part[keep]
        assert (part["day"] + pd.Timedelta(days=h) <= T).all(), "LEAK: label window extends past the cutoff"
        Xs.append(common.model_matrix(part, h, *prep))
        ys.append(y[keep])
        ws.append(np.where(y[keep] == 1, 1.0, 1.0 / neg_rate))
        ds.append(part["day"].to_numpy())
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), np.concatenate(ws), np.concatenate(ds)


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None


def safe_ap(y, p):
    return float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else None


def main():
    p = argparse.ArgumentParser(description="Walk-forward backtest at N random test-period cutoffs (stage 09).")
    p.add_argument("--features", type=str, default=common.FEATURE_MATRIX_PATH)
    p.add_argument("--xgb-params", type=str, default="../outputs/05_models/05_xgboost_best_params.json")
    p.add_argument("--outdir", type=str, default="../outputs/09_backtest")
    p.add_argument("--n-dates", type=int, default=10)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--n-jobs", type=int, default=-1)
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f"Loading {args.features} ...")
    df = common.load_matrix(args.features)
    print(f"Loaded {len(df):,} (cell, origin day) rows, {df['day'].min().date()} -> {df['day'].max().date()}")

    with open(args.xgb_params, encoding="utf-8") as f:
        xgb_info = json.load(f)
    bp = xgb_info["best_params"]
    n_rounds = xgb_info.get("best_iteration") or 200
    spw = xgb_info.get("scale_pos_weight", 1.0)
    print(f"Reusing stage 05's tuned hyperparameters: max_depth={bp['max_depth']}, "
          f"learning_rate={bp['learning_rate']}, n_estimators={n_rounds} (best_iteration), "
          f"scale_pos_weight={spw}")

    base_cols = common.base_feature_columns(df.columns)

    # --- choose cutoffs (test period only, see docstring) ---------------------
    days = np.sort(df["day"].unique())
    eligible = [d for d in days if d > common.VAL_END]
    if len(eligible) < args.n_dates:
        raise SystemExit(f"only {len(eligible)} eligible cutoffs, need {args.n_dates}")
    cutoffs = sorted(rng.choice(eligible, size=args.n_dates, replace=False))
    print(f"\nEligible cutoff window: {pd.Timestamp(eligible[0]).date()} -> "
          f"{pd.Timestamp(eligible[-1]).date()} ({len(eligible)} origin days)")
    print(f"Chose {args.n_dates} random cutoffs (seed={args.seed}): "
          + ", ".join(str(pd.Timestamp(c).date()) for c in cutoffs))

    per_horizon, per_date, top_cells = [], [], []

    for i, T in enumerate(cutoffs, 1):
        T = pd.Timestamp(T)
        history = df[df["day"] < T]
        fc_df = df[df["day"] == T].sort_values(["cell_lat", "cell_lon"]).reset_index(drop=True)
        assert len(fc_df) > 0, f"no forecast rows at {T.date()}"

        # calibration slice = last CALIB_FRAC of training days; fit examples
        # must have their label closed a purge before the slice starts
        tr_days = np.sort(history["day"].unique())
        calib_start = pd.Timestamp(tr_days[int(len(tr_days) * (1 - CALIB_FRAC))])
        fit_end = calib_start - pd.Timedelta(days=FORECAST_HORIZON_DAYS)
        fit_wide = history[history["day"] < calib_start]
        cal_wide = history[history["day"] >= calib_start]

        nan_cols = [c for c in base_cols if history[c].isna().any() or fc_df[c].isna().any()]
        imputer = SimpleImputer(strategy="median").fit(fit_wide[base_cols])
        feature_order = ["horizon_day"] + base_cols + [f"{c}_missing" for c in nan_cols]
        prep = (base_cols, nan_cols, imputer, feature_order)

        Xfit, yfit, wfit, _ = examples(fit_wide, fit_end, prep, NEG_RATE, rng)
        model = XGBClassifier(
            n_estimators=n_rounds, max_depth=bp["max_depth"], learning_rate=bp["learning_rate"],
            objective="binary:logistic", booster="gbtree", tree_method="hist",
            random_state=RANDOM_SEED, scale_pos_weight=spw, n_jobs=args.n_jobs,
        )
        model.fit(Xfit, yfit, sample_weight=wfit, verbose=False)

        Xcal, ycal, _, dcal = examples(cal_wide, T, prep, 1.0, rng)
        cal = calibration.fit_calibrator(model.predict_proba(Xcal)[:, 1], ycal,
                                         Xcal["horizon_day"].to_numpy(), dcal)
        del Xfit, Xcal

        raw = common.predict_wide(lambda X, h: model.predict_proba(X)[:, 1], fc_df, *prep)
        proba = calibration.apply(cal, common.flatten_wide(raw), np.repeat(common.HORIZONS, len(fc_df)))
        out = common.long_frame(fc_df)
        out["proba"] = proba
        out = out.rename(columns={"target": "actual"})

        print(f"\n[{i}/{len(cutoffs)}] cutoff {T.date()}  fit examples={len(yfit):,} (pos {int(yfit.sum()):,})  "
              f"calib examples={len(ycal):,} ({cal['method']})  forecast cells={len(fc_df):,}")

        for h in common.HORIZONS:
            s = out[out["horizon_day"] == h]
            y, pr = s["actual"].to_numpy(), s["proba"].to_numpy()
            top = s.nlargest(TOP_N_CELLS, "proba")
            hits = int(top["actual"].sum())
            per_horizon.append({
                "cutoff": T.date().isoformat(), "horizon_day": h, "n_cells": len(s),
                "actual_events": int(y.sum()), "actual_rate": float(y.mean()),
                "mean_predicted": float(pr.mean()),
                "roc_auc": safe_auc(y, pr), "pr_auc": safe_ap(y, pr),
                "brier": float(brier_score_loss(y, pr)),
                f"hits_in_top{TOP_N_CELLS}": hits,
                f"precision_at_top{TOP_N_CELLS}": hits / TOP_N_CELLS,
            })
            for _, r in top.iterrows():
                top_cells.append({
                    "cutoff": T.date().isoformat(), "horizon_day": h,
                    "cell_lat": r["cell_lat"], "cell_lon": r["cell_lon"],
                    "predicted_proba": round(float(r["proba"]), 4),
                    "actually_happened": int(r["actual"]),
                })

        y_all, p_all = out["actual"].to_numpy(), out["proba"].to_numpy()
        row = {
            "cutoff": T.date().isoformat(), "fit_examples": int(len(yfit)),
            "forecast_rows": int(len(out)),
            "actual_events": int(y_all.sum()), "actual_rate": float(y_all.mean()),
            "mean_predicted": float(p_all.mean()),
            "roc_auc": safe_auc(y_all, p_all), "pr_auc": safe_ap(y_all, p_all),
            "brier": float(brier_score_loss(y_all, p_all)),
        }
        per_date.append(row)
        print(f"     ROC-AUC={row['roc_auc']:.4f}  PR-AUC={row['pr_auc']:.4f}  "
              f"Brier={row['brier']:.4f}  actual_rate={row['actual_rate']:.4f}  "
              f"mean_pred={row['mean_predicted']:.4f}")

    ph = pd.DataFrame(per_horizon)
    pdt = pd.DataFrame(per_date)
    tc = pd.DataFrame(top_cells)
    ph.to_csv(outdir / "09_backtest_per_horizon.csv", index=False)
    pdt.to_csv(outdir / "09_backtest_per_date.csv", index=False)
    tc.to_csv(outdir / "09_backtest_top_cells.csv", index=False)

    print("\n" + "=" * 78)
    print("PER-DATE SUMMARY (each row = an independent model, retrained from scratch)")
    print("=" * 78)
    print(pdt.round(4).to_string(index=False))

    agg = ph.groupby("horizon_day").agg(
        actual_rate=("actual_rate", "mean"), mean_predicted=("mean_predicted", "mean"),
        roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
        **{f"precision_at_top{TOP_N_CELLS}": (f"precision_at_top{TOP_N_CELLS}", "mean")},
    ).reset_index()
    print("\n" + "=" * 78)
    print("SKILL BY FORECAST HORIZON (averaged over all cutoffs)")
    print("=" * 78)
    print(agg.round(4).to_string(index=False))

    summary = {
        "n_cutoffs": len(cutoffs), "seed": args.seed,
        "cutoffs": [pd.Timestamp(c).date().isoformat() for c in cutoffs],
        "cutoff_window": "test period only (after common.VAL_END)",
        "horizon_days": FORECAST_HORIZON_DAYS,
        "hyperparameters_source": "stage 05 05_xgboost_best_params.json (held fixed, refit per cutoff)",
        "calibration": f"per cutoff, fit on the last {CALIB_FRAC:.0%} of training days (purged)",
        "mean_roc_auc": float(pdt["roc_auc"].mean()), "std_roc_auc": float(pdt["roc_auc"].std()),
        "min_roc_auc": float(pdt["roc_auc"].min()), "max_roc_auc": float(pdt["roc_auc"].max()),
        "mean_pr_auc": float(pdt["pr_auc"].mean()),
        "mean_actual_rate_is_pr_auc_baseline": float(pdt["actual_rate"].mean()),
        "mean_brier": float(pdt["brier"].mean()),
        "roc_auc_baseline": 0.5,
        f"mean_precision_at_top{TOP_N_CELLS}": float(ph[f"precision_at_top{TOP_N_CELLS}"].mean()),
    }
    with open(outdir / "09_backtest_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 78)
    print("HEADLINE")
    print("=" * 78)
    print(f"  ROC-AUC across {len(cutoffs)} independent retrains: "
          f"{summary['mean_roc_auc']:.4f} +/- {summary['std_roc_auc']:.4f} "
          f"(min {summary['min_roc_auc']:.4f}, max {summary['max_roc_auc']:.4f})  [0.5 = no skill]")
    print(f"  PR-AUC: {summary['mean_pr_auc']:.4f}  vs base rate "
          f"{summary['mean_actual_rate_is_pr_auc_baseline']:.4f} = what random guessing scores")
    print(f"  Of the {TOP_N_CELLS} riskiest cells named each time, "
          f"{100*summary[f'mean_precision_at_top{TOP_N_CELLS}']:.1f}% really did have an M4.5+ event")

    # --- plots -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(agg["horizon_day"], agg["roc_auc"], marker="o", label="ROC-AUC")
    ax.plot(agg["horizon_day"], agg[f"precision_at_top{TOP_N_CELLS}"], marker="s",
            label=f"Precision @ top {TOP_N_CELLS} cells")
    ax.axhline(0.5, ls="--", c="grey", label="ROC-AUC no-skill (0.5)")
    ax.set_xlabel("Forecast horizon (days ahead)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.set_title(f"Walk-forward skill by horizon ({len(cutoffs)} random cutoffs, retrained each time)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "09_backtest_skill_by_horizon.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(pdt["mean_predicted"], pdt["actual_rate"], s=70)
    for _, r in pdt.iterrows():
        ax.annotate(r["cutoff"][2:], (r["mean_predicted"], r["actual_rate"]),
                    fontsize=7, xytext=(4, 3), textcoords="offset points")
    lim = max(pdt["mean_predicted"].max(), pdt["actual_rate"].max()) * 1.15
    ax.plot([0, lim], [0, lim], ls="--", c="grey", label="perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Actual event rate")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_title("Predicted vs actual, per cutoff date")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "09_backtest_reliability.png", dpi=150)
    plt.close(fig)

    print(f"\nAll backtest artifacts written to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
