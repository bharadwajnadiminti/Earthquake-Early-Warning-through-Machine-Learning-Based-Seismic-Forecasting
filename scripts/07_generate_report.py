#!/usr/bin/env python3
"""
07_generate_report.py

Pulls together the target definition, feature list, model comparison table,
best model and its metrics from every prior stage's saved outputs into one
markdown report meant to be lifted straight into the MSc project report.

Input:  ../outputs/04_features/04_feature_engineering_report.json
        ../outputs/04_features/04_data_dictionary.csv
        ../outputs/05_models/05_split_summary.json
        ../outputs/05_models/05_model_registry.json (+ 05_<key>_params.json)
        ../outputs/06_metrics/06_evaluation_metrics.json
        ../outputs/06_metrics/06_best_model.json
        ../outputs/06_metrics/06_baseline_metrics.json, 06_skill_vs_baselines.csv
Output: ../outputs/07_report/07_final_report.md
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt_pct(x):
    return f"{100 * x:.2f}%"


def main():
    p = argparse.ArgumentParser(description="Generate the final markdown report (stage 07).")
    p.add_argument("--features-dir", type=str, default="../outputs/04_features")
    p.add_argument("--models-dir", type=str, default="../outputs/05_models")
    p.add_argument("--metrics-dir", type=str, default="../outputs/06_metrics")
    p.add_argument("--outdir", type=str, default="../outputs/07_report")
    args = p.parse_args()

    features_dir = Path(args.features_dir)
    models_dir = Path(args.models_dir)
    metrics_dir = Path(args.metrics_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    feat_report = load_json(features_dir / "04_feature_engineering_report.json")
    data_dict = pd.read_csv(features_dir / "04_data_dictionary.csv")
    split_summary = load_json(models_dir / "05_split_summary.json")
    eval_metrics = load_json(metrics_dir / "06_evaluation_metrics.json")
    best_model_report = load_json(metrics_dir / "06_best_model.json")
    comp_df = pd.DataFrame(best_model_report["comparison_table"]).sort_values("roc_auc", ascending=False)

    horizon_metrics_path = metrics_dir / "06_metrics_by_horizon.csv"
    horizon_df = pd.read_csv(horizon_metrics_path) if horizon_metrics_path.exists() else None
    baseline_path = metrics_dir / "06_baseline_metrics.json"
    baseline_report = load_json(baseline_path) if baseline_path.exists() else None
    skill_path = metrics_dir / "06_skill_vs_baselines.csv"
    skill_df = pd.read_csv(skill_path) if skill_path.exists() else None

    # hyperparameters / training details per registered model (stage 05)
    best_params = {}
    reg_path = models_dir / "05_model_registry.json"
    registry = load_json(reg_path) if reg_path.exists() else {}
    for key, entry in registry.items():
        info = {"horizon_kind": entry["kind"], "family": entry["family"],
                "validation_log_loss": entry["val_log_loss"]}
        if entry.get("params_file") and (models_dir / entry["params_file"]).exists():
            info.update(load_json(models_dir / entry["params_file"]))
        if entry.get("arch"):
            info.update({"architecture": entry["arch"], "epochs_trained": entry.get("epochs_trained")})
        best_params[entry["display_name"]] = info

    lines = []
    lines.append("# Automatic Earthquake Forecasting — Final Model Report\n")
    lines.append(
        "Pipeline: seismic data collection -> preprocessing -> feature extraction -> "
        "ML model training -> forecast output -> early warning alert.\n"
    )

    # --- 1. Target definition ------------------------------------------------
    lines.append("## 1. Target Definition\n")
    lines.append(
        f"**Formulation:** spatio-temporal binary classification. The study region is gridded "
        f"into **{feat_report['grid_size_deg']} deg x {feat_report['grid_size_deg']} deg** cells; "
        f"only **active cells** (>= {feat_report['min_events_per_cell']} catalog events) "
        f"are modeled — **{feat_report['n_active_cells']}** of {feat_report['n_total_cells_with_any_event']} "
        f"cells with any recorded event, covering **{feat_report['active_cell_event_coverage_pct']}%** "
        f"of all catalog events.\n"
    )
    if "n_active_cells_by_static_end" in feat_report:
        lines.append(
            f"**Causal cell entry (no selection leakage):** {feat_report['n_active_cells_by_static_end']} cells "
            f"had >= {feat_report['min_events_per_cell']} events by the end of the training period "
            f"({feat_report['static_end']}) and are modeled from their warm-up onward; "
            f"{feat_report['n_cells_joined_after_static_end']} more joined later, each only from the day its "
            f"cumulative count reached {feat_report['min_events_per_cell']}. Each cell's completeness "
            f"magnitude uses only events up to the training end (or its entry day). Earlier versions chose "
            f"cells and Mc from the whole catalog, so test-period events influenced which cells were modeled.\n")
    lines.append(
        f"**Multi-horizon target:** for every active cell *c*, day *t*, and horizon_day *h* in "
        f"1..{feat_report['forecast_horizon_days']}: **y=1** if at least one event with magnitude >= "
        f"**{feat_report['mag_threshold']}** occurs in cell *c* during **(t, t+h]** days (strictly after "
        f"t — features use only information available through end of day t); **y=0** otherwise. Each "
        f"(cell, day) row is expanded into {feat_report['forecast_horizon_days']} output rows (one per "
        f"horizon_day), with `horizon_day` itself included as an ordinary input feature. This lets one "
        f"trained model answer \"risk by tomorrow\" and \"risk by day {feat_report['forecast_horizon_days']}\" "
        f"as genuinely different questions — an earlier version of this project used a single fixed "
        f"{feat_report['forecast_horizon_days']}-day window only, which meant a day-by-day forecast "
        f"dashboard could only ever show one repeated number. See §4b below for evidence this was fixed.\n"
    )
    lines.append(
        f"**Magnitude threshold justification:** M{feat_report['mag_threshold']} is the standard "
        f"\"moderately damaging / broadly felt\" cutoff used in operational seismology and short-term "
        f"forecasting studies. It was also chosen for statistical power: at this catalog's size and "
        f"span, M4.5+ yields a workable ~{fmt_pct(feat_report['target_positive_rate_by_horizon_day'][str(feat_report['forecast_horizon_days'])])} "
        f"positive rate at (cell, day) granularity for the full {feat_report['forecast_horizon_days']}-day "
        f"horizon, versus M5.0+ which would push the positive rate into the low single digits and leave "
        f"too few positive examples per cross-validation fold.\n"
    )
    lines.append(
        f"**Warm-up:** a cell's rows only start once it has accumulated >= {feat_report['warmup_min_events']} "
        f"historical events (insufficient history before that to compute meaningful rolling features).\n"
    )
    lines.append(
        f"- Final feature matrix: **{feat_report['final_row_count']:,}** (cell, origin day) rows x "
        f"{feat_report['forecast_horizon_days']} horizons = "
        f"**{feat_report.get('final_row_count_long', feat_report['final_row_count']):,}** examples, "
        f"**{feat_report['target_positive_count']:,}** positive "
        f"({fmt_pct(feat_report['target_positive_rate'])} averaged across all horizons).\n"
        f"- Date range: {feat_report['date_range'][0]} -> {feat_report['date_range'][1]}\n"
        f"- Rows dropped in per-cell warm-up: {feat_report['rows_dropped_warmup']:,}\n"
        f"- (cell, day) rows dropped (no complete {feat_report['forecast_horizon_days']}-day future window): "
        f"{feat_report['rows_dropped_no_label']:,}\n"
        f"- **Positive rate by horizon_day** (rises with horizon_day - a longer window gives more chances "
        f"for an event, and is the reason a single model trained on this can tell \"risk by tomorrow\" "
        f"apart from \"risk by day {feat_report['forecast_horizon_days']}\"): "
        + ", ".join(f"day {h}: {fmt_pct(r)}" for h, r in
                    sorted(feat_report['target_positive_rate_by_horizon_day'].items(), key=lambda kv: int(kv[0])))
        + "\n"
    )
    lines.append(
        "**Note on formulation:** this is one reasonable, standard choice — not the only one. "
        "A finer grid (0.1-0.5 deg) with a shorter horizon over a single well-studied region "
        "(e.g. California, Japan) would likely forecast better and be more directly comparable to "
        "published regional models; the global/1-degree/7-day choice here maximizes usable positive "
        "examples given the ~21-month catalog window available. See scripts/04_feature_engineering.py "
        "docstring for the full reasoning.\n"
    )

    # --- 2. Feature list -------------------------------------------------------
    lines.append("## 2. Features\n")
    lines.append(f"{len(data_dict)} columns total (including `day`, `cell_lat`, `cell_lon`, and `target`). "
                  "Full data dictionary: `outputs/04_features/04_data_dictionary.csv`.\n")
    lines.append("| Column | Type | % Missing | Description |")
    lines.append("|---|---|---|---|")
    for _, row in data_dict.iterrows():
        lines.append(f"| `{row['column']}` | {row['dtype']} | {row['pct_missing']}% | {row['description']} |")
    lines.append("")

    # --- 3. Train/val/test split ------------------------------------------------
    lines.append("## 3. Chronological Split\n")
    lines.append(
        f"Fixed-date chronological split (`scripts/common.py`; ~70/15/15 of the days), with a "
        f"{split_summary['purge_gap_days']}-day purge gap at each boundary (the label looks up to "
        f"{split_summary['purge_gap_days']} days into the future, so rows near a split boundary would "
        f"otherwise leak information across it). Rows are (cell, origin day); each is scored at all 7 "
        f"horizons.\n"
    )
    lines.append("| Split | Rows | Date range | Positive rate |")
    lines.append("|---|---|---|---|")
    lines.append(f"| Train | {split_summary['train_rows']:,} | {split_summary['train_date_range'][0]} -> "
                  f"{split_summary['train_date_range'][1]} | {fmt_pct(split_summary['train_positive_rate'])} |")
    if split_summary["val_date_range"]:
        lines.append(f"| Val | {split_summary['val_rows']:,} | {split_summary['val_date_range'][0]} -> "
                      f"{split_summary['val_date_range'][1]} | {fmt_pct(split_summary['val_positive_rate'])} |")
    if split_summary["test_date_range"]:
        lines.append(f"| Test | {split_summary['test_rows']:,} | {split_summary['test_date_range'][0]} -> "
                      f"{split_summary['test_date_range'][1]} | {fmt_pct(split_summary['test_positive_rate'])} |")
    lines.append("")

    # --- 4. Model comparison -----------------------------------------------------
    lines.append("## 4. Model Comparison (Test Set)\n")
    lines.append(comp_df.to_markdown(index=False))
    lines.append("")
    lines.append(f"Cross-validation inside the train split: {split_summary.get('cv', 'time-ordered folds')} "
                  f"(see `scripts/05_train_models.py`).\n")

    for name, params in best_params.items():
        lines.append(f"**{name} — best hyperparameters:**")
        lines.append("```json")
        lines.append(json.dumps(params, indent=2))
        lines.append("```\n")

    # --- 4b. Per-horizon breakdown (evidence the day-by-day fix works) --------
    if horizon_df is not None:
        lines.append("## 4b. Risk by Forecast Horizon (Test Set)\n")
        lines.append(
            "Direct evidence that the multi-horizon target (Section 1) actually gives day-by-day "
            "variation instead of one repeated number: mean predicted P(event by horizon_day) for each "
            "model, split out by horizon_day. It should climb monotonically with horizon_day (a longer "
            "window gives more chances for an event) and differ visibly between horizon_day=1 and "
            "horizon_day=7 — the two things a single-fixed-window model could never do.\n"
        )
        lines.append(horizon_df.round(4).to_markdown(index=False))
        lines.append("")
        lines.append("Plot: `outputs/06_metrics/06_risk_by_horizon.png`.\n")

    # --- 4c. Baselines and skill ------------------------------------------------
    if baseline_report is not None:
        lines.append("## 4c. Skill Relative to Baselines (Test Set)\n")
        lines.append(
            "ROC-AUC alone overstates forecasting skill here: knowing which cells are seismically "
            "active already ranks rows well. The same test rows are therefore scored for three "
            "reference forecasts, all fit on the train split only (`scripts/baselines.py`): the "
            "cell's historical base rate, recent-activity persistence (how recently the cell had an "
            "M4.5+ event), and a simplified ETAS / Omori-Utsu model - the standard reference model "
            "in short-term earthquake forecasting.\n")
        rows = [{"forecast": name, **{k: m[k] for k in ("roc_auc", "pr_auc", "brier", "log_loss", "mean_predicted")}}
                for name, m in baseline_report["metrics"].items()]
        for name, m in eval_metrics.items():
            rows.append({"forecast": name, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
                         "brier": m["brier_score"], "log_loss": m.get("log_loss")})
        lines.append(pd.DataFrame(rows).round(4).to_markdown(index=False))
        lines.append("")
        etas = baseline_report["fitted_params"].get("Baseline: ETAS (Omori-Utsu)")
        if etas:
            lines.append("ETAS baseline fitted parameters: " + ", ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in etas.items()) + "\n")
        if skill_df is not None:
            lines.append(
                "Skill of each model relative to each reference: Brier skill score (BSS = 1 - "
                "Brier/Brier_ref, >0 is better than the reference), information gain (difference in "
                "mean log-likelihood, nats per row and per positive event, >0 is better), and PR-AUC "
                "lift (ratio).\n")
            lines.append(skill_df.round(4).to_markdown(index=False))
            lines.append("")

    # --- 5. Best model --------------------------------------------------------
    lines.append("## 5. Best Model\n")
    lines.append(f"**{best_model_report['best_model']}**\n")
    lines.append(best_model_report["justification"] + "\n")
    bm = best_model_report["metrics"]
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| ROC-AUC | {bm['roc_auc']:.4f} |")
    lines.append(f"| PR-AUC (Average Precision) | {bm['pr_auc']:.4f} |")
    lines.append(f"| Precision @ 0.5 | {bm['precision_at_0.5']:.4f} |")
    lines.append(f"| Recall @ 0.5 | {bm['recall_at_0.5']:.4f} |")
    lines.append(f"| F1 @ 0.5 | {bm['f1_at_0.5']:.4f} |")
    lines.append(f"| Best F1 threshold | {bm['best_f1_threshold']:.4f} |")
    lines.append(f"| F1 @ best threshold | {bm['f1_at_best_f1_threshold']:.4f} |")
    lines.append(f"| Brier score (calibration) | {bm['brier_score']:.4f} |")
    if "log_loss" in bm:
        lines.append(f"| Log-loss | {bm['log_loss']:.4f} |")
    lines.append(f"| Confusion matrix @ 0.5 [[TN,FP],[FN,TP]] | {bm['confusion_matrix_at_0.5']} |")
    lines.append("")
    lines.append("Plots: `outputs/06_metrics/06_roc_curves.png`, `06_pr_curves.png`, "
                  "`06_confusion_matrices.png`, `06_calibration_curves.png`, "
                  "`06_feature_importance_<model>.png`.\n")

    lines.append("## 6. Forecast Dashboard (Web App)\n")
    lines.append(
        "`08_webapp/` implements the proposal's last two pipeline steps - "
        "**forecast output -> early warning alert** - as a local interactive "
        "dashboard: a live risk map with a \"days ahead\" slider (1-7) that now "
        "shows a genuinely different, model-predicted probability at each "
        "position (see Section 4b - this required the multi-horizon target "
        "change in Section 1; an earlier version showed one repeated number at "
        "every slider position), plus a per-cell Gutenberg-Richter magnitude "
        "readout (most-likely / severe-scenario, not a single deterministic "
        "value). It reuses `scripts/04_feature_engineering.py`'s own functions "
        "to compute each active cell's current feature row (the one row the "
        "training matrix above deliberately omits, since its label isn't "
        "knowable yet), so it can never compute a feature differently than "
        "the models were trained on. Run with `py -3.14 app.py` from `08_webapp/` -> "
        "http://127.0.0.1:5000 (the map needs a Google Maps API key in "
        "`08_webapp/.google_maps_key`). "
        "See `08_webapp/README.md` for the full feature list.\n"
    )

    lines.append("## 7. Reproducing This Report\n")
    lines.append("```\ncd scripts\npy -3.14 01_fetch_and_update_data.py\npy -3.14 03_preprocess.py\n"
                  "py -3.14 04_feature_engineering.py\npy -3.14 05_train_models.py\n"
                  "py -3.14 06_evaluate_models.py\npy -3.14 07_generate_report.py\npy -3.14 09_backtest.py\n"
                  "cd ../08_webapp && py -3.14 app.py  # forecast dashboard\n```\n")
    lines.append("See the top-level `README.md` for the full pipeline description.\n")

    report_text = "\n".join(lines)
    out_path = outdir / "07_final_report.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"Final report written to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
