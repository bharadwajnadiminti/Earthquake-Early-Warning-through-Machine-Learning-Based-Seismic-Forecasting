"""Collect every number quoted in slides.md, with its source file, into
presentation/assets/facts.json (and print it). Re-run after the pipeline
changes, then update slides.md from the printed values."""
import json

import pandas as pd

from style import OUT, ROOT

O = ROOT / "outputs"
F = {}


def put(key, value, source):
    F[key] = {"value": value, "source": source}


def j(p):
    return json.loads((O / p).read_text(encoding="utf-8"))


c = j("02_processed/02_cleaning_report.json")
put("catalog_raw_rows", c["steps"][0]["rows"], "outputs/02_processed/02_cleaning_report.json")
put("catalog_clean_rows", c["final_row_count"], "outputs/02_processed/02_cleaning_report.json")
put("catalog_date_range", c["final_date_range"], "outputs/02_processed/02_cleaning_report.json")
put("cleaning_removed", c["removed"], "outputs/02_processed/02_cleaning_report.json")

r = j("03_features/03_feature_engineering_report.json")
for k in ("n_active_cells", "n_active_cells_by_static_end", "n_cells_joined_after_static_end",
          "n_total_cells_with_any_event", "active_cell_event_coverage_pct", "final_row_count", "final_row_count_long",
          "target_positive_count", "target_positive_rate", "target_positive_rate_by_horizon_day", "mag_threshold",
          "min_events_per_cell", "warmup_min_events", "final_column_count"):
    put(k, r[k], "outputs/03_features/03_feature_engineering_report.json")

fc = j("04_models/04_feature_columns.json")
put("n_base_features", len(fc["base_columns"]), "outputs/04_models/04_feature_columns.json")
put("n_missing_flags", len(fc["nan_indicator_source_columns"]), "outputs/04_models/04_feature_columns.json")
put("n_tree_inputs", len(fc["feature_columns"]), "outputs/04_models/04_feature_columns.json")

s = j("04_models/04_split_summary.json")
put("split", {k: s[k] for k in ("train_rows", "val_rows", "test_rows", "train_date_range", "val_date_range",
                                "test_date_range", "train_positive_rate", "val_positive_rate", "test_positive_rate")},
    "outputs/04_models/04_split_summary.json")

reg = j("04_models/04_model_registry.json")
put("registry", {e["display_name"]: {"kind": e["kind"], "val_log_loss": round(e["val_log_loss"], 5)}
                 for e in reg.values()}, "outputs/04_models/04_model_registry.json")
put("training_seconds", j("04_models/04_training_timings.json"), "outputs/04_models/04_training_timings.json")

ev = j("05_metrics/05_evaluation_metrics.json")
put("test_metrics", {n: {k: round(m[k], 4) for k in ("roc_auc", "pr_auc", "brier_score", "log_loss")}
                     for n, m in ev.items()}, "outputs/05_metrics/05_evaluation_metrics.json")
bl = j("05_metrics/05_baseline_metrics.json")
put("baseline_metrics", {n: {k: round(m[k], 4) for k in ("roc_auc", "pr_auc", "brier", "log_loss")}
                         for n, m in bl["metrics"].items()}, "outputs/05_metrics/05_baseline_metrics.json")
put("etas_params", bl["fitted_params"]["Baseline: ETAS (Omori-Utsu)"], "outputs/05_metrics/05_baseline_metrics.json")
put("best_model", j("05_metrics/05_best_model.json")["best_model"], "outputs/05_metrics/05_best_model.json")
ce = pd.read_csv(O / "05_metrics/05_calibration_effect.csv")
put("calibration_effect", ce[["model", "calibrator", "raw_brier", "cal_brier", "raw_mean_predicted",
                              "cal_mean_predicted", "positive_rate"]].round(4).to_dict("records"),
    "outputs/05_metrics/05_calibration_effect.csv")
ci = pd.read_csv(O / "05_metrics/05_bootstrap_ci.csv")
put("ci_vs_etas", ci[ci["metric"].str.endswith("_minus_ref")].round(5).to_dict("records"),
    "outputs/05_metrics/05_bootstrap_ci.csv")
hz = pd.read_csv(O / "05_metrics/05_metrics_by_horizon.csv")
put("by_horizon", hz[hz["model"].isin([F["best_model"]["value"], "Baseline: ETAS (Omori-Utsu)"])]
    [["model", "horizon_day", "positive_rate", "pr_auc", "roc_auc"]].round(4).to_dict("records"),
    "outputs/05_metrics/05_metrics_by_horizon.csv")

bt = j("06_backtest/06_backtest_summary.json")
put("backtest", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in bt.items()},
    "outputs/06_backtest/06_backtest_summary.json")

cat = pd.read_csv(O / "02_processed/02_cleaned_catalog.csv", usecols=["time", "latitude", "longitude", "depth",
                                                                      "mag", "magType", "net", "place"])
sample = cat[cat["mag"] >= 4.5].tail(5)
put("catalog_sample_rows", sample.to_dict("records"), "outputs/02_processed/02_cleaned_catalog.csv (last 5 M>=4.5 rows)")
fm = pd.read_parquet(O / "03_features/03_feature_matrix.parquet",
                     columns=["day", "cell_lat", "cell_lon", "rolling_count_30d", "sig_count_30d", "omori_rate_own",
                              "cell_hit_rate_h7", "b_value_365d", "target_h1", "target_h7"])
fsample = pd.concat([fm[fm["target_h7"] == 1].tail(2), fm[fm["target_h7"] == 0].tail(2)])
fsample["day"] = fsample["day"].astype(str).str[:10]
put("feature_sample_rows", fsample.round(3).to_dict("records"), "outputs/03_features/03_feature_matrix.parquet")

(OUT / "facts.json").write_text(json.dumps(F, indent=2, default=str), encoding="utf-8")
print(json.dumps(F, indent=1, default=str)[:12000])
