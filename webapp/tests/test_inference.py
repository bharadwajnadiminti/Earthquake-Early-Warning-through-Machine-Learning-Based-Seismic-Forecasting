"""
Tests for inference.py - the shared, cached inference logic behind both
routes in app.py.

Design note: two different data sources are used deliberately.
- The tiny `synthetic_catalog` fixture (see conftest.py) gives fast,
  fully-controlled tests of *logic* - active-cell threshold behaviour,
  column shape, no-target guarantee - without paying for a ~15s read of
  the real 234k-row catalog.
- The session-scoped `_warm_inference_cache` autouse fixture (also in
  conftest.py) already ran get_forecast() once against the REAL committed
  pipeline outputs before any test here runs, so tests that need to prove
  "this really works end-to-end against the real trained model" (not a
  fake stand-in) just read that already-populated cache - no extra cost,
  and no drift from what's actually shipped in outputs/.
"""

import json
import numpy as np
import pandas as pd
import pytest

import inference


# ---------------------------------------------------------------------------
# Module-level constants and one-off setup
# ---------------------------------------------------------------------------

def test_module_constants():
    assert inference.FORECAST_HORIZON_DAYS == 7
    assert inference.MAG_THRESHOLD == 4.5
    # best = the registry's lowest validation log-loss (stage 04), never hard-coded
    registry = json.loads((inference.MODELS_DIR / "04_model_registry.json").read_text())
    assert inference.BEST_MODEL_KEY == min(registry, key=lambda k: registry[k]["val_log_loss"])
    assert inference.BEST_MODEL_KEY in inference.MODEL_KEYS
    assert inference.FEATURE_DISPLAY_COLS[0] == "historical_event_count"


def test_load_feature_engineering_module_exposes_expected_api():
    # inference.py imports scripts/03_build_features.py by file path
    # (its name starts with a digit) rather than reimplementing anything
    # from it - assert the loaded module actually has what inference.py
    # relies on, and that its constants agree with what got copied up into
    # inference.py's own module-level names.
    mod = inference._load_feature_engineering_module()
    assert callable(mod.compute_cell_features)
    assert callable(mod.maxc_completeness_magnitude)
    assert mod.FORECAST_HORIZON_DAYS == inference.FORECAST_HORIZON_DAYS
    assert mod.MIN_EVENTS_PER_CELL == 50


def test_model_artifacts_loaded_at_import_match_the_model_registry():
    # _load_model_artifacts() already ran once at import time against the
    # real outputs/04_models/ - every model in stage 04's registry (models
    # trained on the current data) is loaded, and nothing else (stage 04
    # deletes models trained on other data).
    registry = json.loads((inference.MODELS_DIR / "04_model_registry.json").read_text())
    assert set(inference._MODELS.keys()) == set(registry)
    assert len(inference._BASE_COLS) > 0
    assert len(inference._FEATURE_COLS) > len(inference._BASE_COLS)  # + _missing indicator cols
    assert len(inference._NAN_SOURCE_COLS) > 0


def test_load_model_artifacts_skips_missing_model_files(tmp_path, monkeypatch):
    """_load_model_artifacts's `if path.exists(): models[key] = ...` guard
    is the only branch that can't be exercised by the real, fully-populated
    outputs/04_models/ directory - build a deliberately incomplete one."""
    import shutil
    import joblib

    real_dir = inference.MODELS_DIR
    tmp_models = tmp_path / "04_models"
    tmp_models.mkdir()
    shutil.copy(real_dir / "04_feature_columns.json", tmp_models / "04_feature_columns.json")
    shutil.copy(real_dir / "04_imputer.pkl", tmp_models / "04_imputer.pkl")
    # Only xgboost's model file exists; adaboost_dt/_rf are deliberately absent.
    joblib.dump({"stub": "not a real model, just needs to be loadable"},
                tmp_models / "04_model_xgboost.pkl")

    monkeypatch.setattr(inference, "MODELS_DIR", tmp_models)
    feature_cols, base_cols, nan_source_cols, imputer, models = inference._load_model_artifacts()

    assert set(models.keys()) == {"xgboost"}
    assert "adaboost_dt" not in models
    assert "adaboost_rf" not in models
    assert isinstance(feature_cols, list) and len(feature_cols) > 0
    assert isinstance(base_cols, list) and len(base_cols) > 0
    assert isinstance(nan_source_cols, list)


def test_check_model_matches_schema_rejects_a_model_from_another_run():
    class FakeModel:
        feature_names_in_ = ["horizon_day", "a_feature_the_schema_does_not_declare"]
    with pytest.raises(RuntimeError, match="different feature set"):
        inference._check_model_matches_schema("xgboost", FakeModel(), ["horizon_day", "cell_lat"])


def test_load_calibrators_skips_models_without_one(tmp_path, monkeypatch):
    (tmp_path / "04_calibrator_xgboost.json").write_text('{"method": "platt", "coef": [1.0], "intercept": 0.0}')
    monkeypatch.setattr(inference, "MODELS_DIR", tmp_path)
    cals = inference._load_calibrators()
    assert set(cals) == {"xgboost"}


def test_predictions_are_calibrated_probabilities():
    # the live forecast goes through the validation-fit calibration map, so
    # its average over all cells must sit near the real event rate (a few
    # percent), not near the ~0.25 the raw class-weighted scores averaged
    day_df, _, _ = inference.get_forecast(horizon_day=7)
    for key in inference.MODEL_KEYS:
        assert 0.005 < day_df[f"proba_{key}"].astype(float).mean() < 0.15, key


# ---------------------------------------------------------------------------
# _compute_live_features - fast, synthetic-data branch tests
# ---------------------------------------------------------------------------

def test_compute_live_features_explicit_threshold_includes_sparse_cell(synthetic_catalog):
    live, asof_date = inference._compute_live_features(min_events_per_cell=2, n_lookback_days=5)

    cells = set(zip(live["cell_lat"], live["cell_lon"]))
    assert (10.5, 20.5) in cells   # cell A: 50 events
    assert (5.5, 5.5) in cells     # cell B: 3 events, >= explicit threshold of 2
    assert (-5.5, -5.5) not in cells  # cell C: 1 event, < explicit threshold of 2

    assert not any(c.startswith("target_h") for c in live.columns)
    assert {"doy_sin", "doy_cos", "day", "mc_cell"} <= set(live.columns)
    assert live["doy_sin"].between(-1, 1).all()
    assert live["doy_cos"].between(-1, 1).all()
    # n_lookback_days=5 rows per active cell, no more, no less.
    assert (live.groupby(["cell_lat", "cell_lon"]).size() == 5).all()
    assert isinstance(asof_date, pd.Timestamp)


def test_compute_live_features_default_threshold_excludes_sparse_cells(synthetic_catalog):
    # No min_events_per_cell passed -> falls back to the real pipeline's
    # MIN_EVENTS_PER_CELL (50), which only cell A (50 events) clears.
    live, _ = inference._compute_live_features()

    cells = set(zip(live["cell_lat"], live["cell_lon"]))
    assert cells == {(10.5, 20.5)}


def test_compute_live_features_real_catalog_matches_warmed_cache():
    # Confidence that the function behaves the same way against the REAL
    # committed catalog as the already-warmed session cache did (same
    # active-cell count, same most-recent day) - without paying for a
    # second ~15s read of it.
    assert inference._cache["forecast_df"] is not None
    real_cells = inference._cache["forecast_df"][["cell_lat", "cell_lon"]].drop_duplicates()
    # At least the active cells stage 03 reported for the matrix the models
    # were trained on. Not equal: a cell becomes active once it has
    # MIN_EVENTS_PER_CELL events, and the catalog only grows, so refreshing
    # it for the dashboard (stages 01-02) can add cells but never drop one.
    report = json.loads((inference.ROOT / "outputs/03_features/03_feature_engineering_report.json").read_text())
    assert len(real_cells) >= report["n_active_cells"]


# ---------------------------------------------------------------------------
# _expand_horizons
# ---------------------------------------------------------------------------

def test_expand_horizons_repeats_each_row_once_per_horizon_day():
    today_df = pd.DataFrame([{"cell_lat": 1.5, "cell_lon": 2.5, "x": 10.0},
                              {"cell_lat": 3.5, "cell_lon": 4.5, "x": 20.0}])
    expanded = inference._expand_horizons(today_df)

    assert len(expanded) == len(today_df) * inference.FORECAST_HORIZON_DAYS
    assert set(expanded["horizon_day"].unique()) == set(range(1, inference.FORECAST_HORIZON_DAYS + 1))
    # Every horizon_day slice has the original rows, unchanged except the new column.
    for h in range(1, inference.FORECAST_HORIZON_DAYS + 1):
        slice_h = expanded[expanded["horizon_day"] == h].drop(columns=["horizon_day"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(slice_h, today_df.reset_index(drop=True))


# ---------------------------------------------------------------------------
# _magnitude_estimate
# ---------------------------------------------------------------------------

def test_magnitude_estimate_prefers_90d_b_value_and_orders_severe_above_likely():
    live_df = pd.DataFrame([
        {"b_value_90d": 1.0, "b_value_365d": 0.5},   # 90d present -> used
        {"b_value_90d": np.nan, "b_value_365d": 0.8},  # 90d NaN -> falls back to 365d
        {"b_value_90d": np.nan, "b_value_365d": np.nan},  # both NaN -> DEFAULT_B_VALUE
    ])
    mag = inference._magnitude_estimate(live_df)

    assert (mag["mag_severe"] >= mag["mag_likely"]).all()  # severe (10% exceedance) is always the higher magnitude
    assert (mag["mag_likely"] >= inference.MAG_THRESHOLD).all()  # never below the threshold that conditions this
    assert mag.notna().all().all()  # the DEFAULT_B_VALUE fallback means this is never NaN


def test_magnitude_estimate_matches_gutenberg_richter_formula():
    live_df = pd.DataFrame([{"b_value_90d": 1.2, "b_value_365d": np.nan}])
    mag = inference._magnitude_estimate(live_df)

    expected_likely = inference._feat_mod.magnitude_quantile(1.2, inference.MAG_THRESHOLD, 0.5)
    assert mag["mag_likely"].iloc[0] == pytest.approx(expected_likely)


# ---------------------------------------------------------------------------
# _predict_all_models - fast, synthetic-row unit test of the real models
# ---------------------------------------------------------------------------

def test_predict_all_models_synthetic_rows():
    base_cols = inference._BASE_COLS

    row_complete = {c: 1.0 for c in base_cols}
    row_missing = dict(row_complete)
    for c in inference._NAN_SOURCE_COLS:
        row_missing[c] = np.nan  # exercises the missing-indicator + imputer fill-in path

    df = pd.DataFrame([row_complete, row_missing])
    df["horizon_day"] = [1, 7]
    proba = inference._predict_all_models(df)

    assert set(proba.keys()) == set(inference._MODELS.keys())
    for key, arr in proba.items():
        assert len(arr) == 2
        assert np.all((arr >= 0) & (arr <= 1))


def test_predict_all_models_without_live_sequences_uses_quiet_windows(monkeypatch):
    # before the first refresh there is no live activity sequence; the
    # neural sequence models then read an all-quiet window instead of failing
    monkeypatch.setitem(inference._cache, "sequences", None)
    df = pd.DataFrame([{c: 1.0 for c in inference._BASE_COLS}])
    df["horizon_day"] = [3]
    assert inference._sequence_store().windows(df).sum() == 0
    proba = inference._predict_all_models(df)
    assert all(0 <= arr[0] <= 1 for arr in proba.values())


# ---------------------------------------------------------------------------
# get_forecast - cache lifecycle (reuses the session-warmed cache)
# ---------------------------------------------------------------------------

def test_get_forecast_horizon_day_clamping():
    _, asof_neg, end_neg = inference.get_forecast(horizon_day=-5)
    _, asof_one, end_one = inference.get_forecast(horizon_day=1)
    _, asof_huge, end_huge = inference.get_forecast(horizon_day=99999)
    _, asof_max, end_max = inference.get_forecast(horizon_day=inference.FORECAST_HORIZON_DAYS)

    assert asof_neg == asof_one == asof_max  # same today-snapshot regardless of horizon_day
    assert end_neg == end_one                # too-small clamps to horizon_day=1
    assert end_huge == end_max                # too-large clamps to the max horizon_day


def test_get_forecast_returns_one_row_per_active_cell_for_selected_horizon():
    day_df, asof_date, horizon_end_date = inference.get_forecast(horizon_day=3)

    assert len(day_df) == len(day_df[["cell_lat", "cell_lon"]].drop_duplicates())  # one row per cell
    assert "horizon_day" not in day_df.columns  # dropped before returning
    assert (horizon_end_date - asof_date).days == 3
    assert isinstance(asof_date, pd.Timestamp)


def test_get_forecast_different_horizons_share_the_same_snapshot_but_differ_in_output():
    # Regression guard for the bug this was built to fix: an earlier version
    # of the target/model only had one fixed 7-day window, so every horizon
    # produced an identical forecast. Now horizon_day is a real input
    # feature - the underlying snapshot (asof_date) is the same, but the
    # predicted probabilities for horizon_day=1 vs. =7 should genuinely
    # differ across the active-cell population.
    day1_df, asof1, _ = inference.get_forecast(horizon_day=1)
    day7_df, asof7, _ = inference.get_forecast(horizon_day=7)

    assert asof1 == asof7  # both computed from the same today-snapshot
    proba1 = day1_df.sort_values(["cell_lat", "cell_lon"])[f"proba_{inference.BEST_MODEL_KEY}"].to_numpy()
    proba7 = day7_df.sort_values(["cell_lat", "cell_lon"])[f"proba_{inference.BEST_MODEL_KEY}"].to_numpy()
    assert not np.allclose(proba1, proba7)  # NOT the same forecast replayed at every horizon


def test_get_forecast_force_refresh_recomputes():
    inference.get_forecast()
    before_id = id(inference._cache["forecast_df"])

    inference.get_forecast(force_refresh=True)
    after_id = id(inference._cache["forecast_df"])

    assert after_id != before_id  # a genuinely new DataFrame was computed, not just reused


# ---------------------------------------------------------------------------
# get_recent_significant_quakes
# ---------------------------------------------------------------------------

def test_get_recent_significant_quakes_default_shape():
    results = inference.get_recent_significant_quakes()
    assert isinstance(results, list)
    for row in results:
        assert {"time", "latitude", "longitude", "depth", "mag", "place"} <= set(row.keys())
        assert row["mag"] >= 4.5
        assert isinstance(row["time"], str)  # converted from Timestamp


def test_get_recent_significant_quakes_empty_for_impossible_threshold():
    assert inference.get_recent_significant_quakes(days=30, min_mag=15.0) == []


def test_get_recent_significant_quakes_wider_window_has_at_least_as_many():
    narrow = inference.get_recent_significant_quakes(days=10, min_mag=4.5)
    wide = inference.get_recent_significant_quakes(days=3650, min_mag=4.5)
    assert len(wide) >= len(narrow)


# ---------------------------------------------------------------------------
# get_model_metrics / model_display_names
# ---------------------------------------------------------------------------

def test_get_model_metrics():
    result = inference.get_model_metrics()
    assert set(result.keys()) == {"metrics", "best_model", "justification"}
    # stage 05 and the dashboard pick the same model (lowest validation log-loss)
    assert result["best_model"] == inference.MODEL_KEYS[inference.BEST_MODEL_KEY][0]
    assert isinstance(result["metrics"], dict)
    assert isinstance(result["justification"], str) and result["justification"]


def test_model_display_names():
    registry = json.loads((inference.MODELS_DIR / "04_model_registry.json").read_text())
    assert inference.model_display_names() == {k: e["display_name"] for k, e in registry.items()}
