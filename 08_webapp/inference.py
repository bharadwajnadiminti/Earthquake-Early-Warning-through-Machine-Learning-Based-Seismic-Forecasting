#!/usr/bin/env python3
"""
inference.py

Shared, cached inference logic for the stage 08 forecast dashboard
(app.py). Deliberately does NOT reimplement feature engineering: it
imports scripts/04_feature_engineering.py directly (by file path, since
its filename starts with a digit and can't be a normal import target) and
reuses its exact `compute_cell_features` / `maxc_completeness_magnitude`
functions and constants. This guarantees the live dashboard can never
drift from what the models were actually trained on.

Why this is needed at all: stage 04's own committed
outputs/04_features/04_feature_matrix.csv deliberately DROPS the most
recent FORECAST_HORIZON_DAYS-1 rows per cell (`dropna(subset=["target_h7"])`
before the multi-horizon melt) because their target label isn't knowable
yet — that's correct for *training* data, but it means the matrix has no
row for "today", which is exactly the row a live forecast dashboard needs.
This module recomputes today's feature row per active cell (reusing the
same rolling-window code), without ever touching the target column.

Note on the "day slider" in the UI (fixed - read this if you're wondering
why this looks different from an older version): stage 04 used to label
each (cell, day) with a single fixed "does an event happen in the next 7
days" target, which meant a model trained on it could only ever produce
ONE probability per cell, no matter which day of the 7-day window you
asked about — moving the old slider just replayed the same number at
every position. Stage 04 now labels every horizon_day in 1..
FORECAST_HORIZON_DAYS separately (see its docstring), and `horizon_day` is
an input feature the models were retrained on. So this module computes
ONE feature snapshot for today (`_compute_live_features`), then expands it
into FORECAST_HORIZON_DAYS rows per cell — one per horizon_day
(`_expand_horizons`) — and predicts each separately. The slider now
directly selects horizon_day, and the numbers it shows are genuinely
different per position because the model was trained to treat "risk by
tomorrow" and "risk by day 7" as different questions.

Magnitude readout: the classifier only ever answers "will a
>=MAG_THRESHOLD event happen" — a single deterministic magnitude number
isn't something a short-term forecasting model can honestly produce.
`_magnitude_estimate` instead reports the Gutenberg-Richter-implied
magnitude distribution *conditional on* such an event occurring (using
scripts/04_feature_engineering.py's `magnitude_exceedance_prob` /
`magnitude_quantile` and each cell's own b-value) — a most-likely magnitude
and a "could reach this in a severe scenario" figure, not a point forecast.

Probabilities shown are CALIBRATED: each model's raw score goes through
the validation-fit calibration map stage 05 wrote
(05_calibrator_<key>.json, applied with scripts/calibration.py - the same
code stage 06 scores). Raw boosted-tree scores overstated the real event
rate several-fold, so showing them as probabilities would mislead.

Active cells: stage 04's own causal rule (active_cell_table), applied to
today's catalog - cells with >= 50 events by the end of the training
period (with the Mc estimated from training-period events, exactly as in
training), plus any cell that has reached 50 events since (Mc from events
up to the day it qualified). So a new sequence in a previously quiet cell
appears on the map as soon as it qualifies, and nothing is computed with a
rule the models were not trained under. Only the last LIVE_LOOKBACK_DAYS
of daily history is recomputed per refresh (the longest trailing window is
365 days; compute_cell_features offsets the expanding counts by the events
before that window).

Models: every model in stage 05's registry (05_model_registry.json -
boosted trees, AdaBoost, Keras neural nets), predicted through
scripts/model_registry.py, the same code stage 06 scores; the "best" model
is the registry's lowest validation log-loss. The neural sequence models
read each cell's last 30 days of activity, built live with stage 04's
daily_sequence_array.

Input:  ../outputs/03_processed/03_cleaned_catalog.csv (stage 03 output)
        ../outputs/05_models/05_feature_columns.json, 05_imputer.pkl,
        05_model_{adaboost_dt,adaboost_rf,xgboost}.pkl,
        05_calibrator_{adaboost_dt,adaboost_rf,xgboost}.json (stage 05 output)
        ../outputs/06_metrics/06_evaluation_metrics.json, 06_best_model.json
        (stage 06 output, for the metrics panel)
"""

import importlib.util
import json
import sys
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
PROCESSED_DIR = ROOT / "outputs" / "03_processed"
MODELS_DIR = ROOT / "outputs" / "05_models"
METRICS_DIR = ROOT / "outputs" / "06_metrics"
LIVE_LOOKBACK_DAYS = 400   # >= the longest trailing window (365d) plus a margin for the decays

FEATURE_DISPLAY_COLS = [
    "historical_event_count", "days_since_last_event",
    "rolling_count_7d", "rolling_count_30d", "rolling_count_90d",
    "rolling_max_mag_365d", "mc_cell", "b_value_90d", "b_value_365d",
    "sig_count_30d", "days_since_last_sig", "cell_hit_rate_h7", "omori_rate_own",
]


def _load_script_module(filename, module_name):
    """Import a scripts/ file by path (04_feature_engineering.py's name
    starts with a digit, so it can't be a normal `import`). Executing the
    module only defines functions/constants - any `main()` is guarded by
    `if __name__ == "__main__"` and never runs here."""
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))   # the stage modules import each other (e.g. `import common`)
    spec = importlib.util.spec_from_file_location(module_name, str(SCRIPTS_DIR / filename))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_feature_engineering_module():
    return _load_script_module("04_feature_engineering.py", "stage04_feature_engineering")


_feat_mod = _load_feature_engineering_module()
_calibration = _load_script_module("calibration.py", "stage05_calibration")
import common as _common  # noqa: E402 (scripts/ is on sys.path after the loads above)
import model_registry as _registry  # noqa: E402

_REGISTRY = _registry.read_registry(MODELS_DIR)
MODEL_KEYS = {k: (e["display_name"], e["file"]) for k, e in _REGISTRY.items()}
BEST_MODEL_KEY = _registry.best_key(_REGISTRY)
FORECAST_HORIZON_DAYS = _feat_mod.FORECAST_HORIZON_DAYS  # max horizon_day (7)
MAG_THRESHOLD = 4.5

_lock = threading.Lock()
_cache = {"forecast_df": None, "asof_date": None}

_TARGET_COLS = [f"target_h{d}" for d in range(1, FORECAST_HORIZON_DAYS + 1)]


STATIC_END = _common.TRAIN_END


def _active_cells(df, min_events_per_cell=None):
    """[(cell_lat_floor, cell_lon_floor, mc_cell)] for the live forecast -
    stage 04's causal rule on the current catalog (see module docstring)."""
    mep = min_events_per_cell or _feat_mod.MIN_EVENTS_PER_CELL
    tbl = _feat_mod.active_cell_table(df, STATIC_END + pd.Timedelta(days=1), mep)
    return list(zip(tbl["cell_lat_floor"], tbl["cell_lon_floor"], tbl["mc_cell"]))


def _compute_live_features(min_events_per_cell=None, n_lookback_days=1):
    """Recompute the last `n_lookback_days` feature rows (one per day) for
    every active cell, using the committed cleaned catalog
    (outputs/03_processed/03_cleaned_catalog.csv). `compute_cell_features`
    already returns a full per-cell daily time series, so keeping the last
    N rows instead of just the last one costs essentially nothing extra.
    Returns a DataFrame: n_lookback_days rows per active cell (no target_h*
    columns - they're not knowable for any of these recent days). Default
    n_lookback_days=1 -> just today's row, which is all the live dashboard
    needs now that horizon_day (not which day this snapshot was taken) is
    what varies the forecast."""
    mag_threshold = MAG_THRESHOLD

    catalog_path = PROCESSED_DIR / "03_cleaned_catalog.csv"
    df = pd.read_csv(catalog_path, usecols=["time", "latitude", "longitude", "depth", "mag"])
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True)

    df["cell_lat_floor"] = np.floor(df["latitude"]).astype(int)
    df["cell_lon_floor"] = np.floor(df["longitude"]).astype(int)

    cells = _active_cells(df, min_events_per_cell)
    active_cells = pd.MultiIndex.from_tuples([(a, b) for a, b, _ in cells],
                                             names=["cell_lat_floor", "cell_lon_floor"])
    mc_by_cell = {(a, b): mc for a, b, mc in cells}

    df_active = df.set_index(["cell_lat_floor", "cell_lon_floor"])
    df_active = df_active.loc[df_active.index.isin(active_cells)].reset_index()

    last_day = df["time"].dt.floor("D").max()
    all_days = pd.date_range(max(df["time"].dt.floor("D").min(), last_day - pd.Timedelta(days=LIVE_LOOKBACK_DAYS)),
                             last_day, freq="D", tz="UTC")
    asof_date = all_days[-1]

    # neighbor_decay_count_hl{N}d (stage 04's spatial feature: exponentially
    # decayed activity in a cell's 8 surrounding cells) is a CROSS-cell
    # computation, done once outside the per-cell loop in stage 04's main()
    # - not something compute_cell_features itself produces. Reusing stage
    # 04's own function here (not reimplementing it) so the live dashboard
    # can never drift from what the models were actually trained on, same
    # principle as everything else in this module.
    neighbor_activity = _feat_mod.compute_neighbor_decay_activity(
        df, active_cells, all_days, _feat_mod.NEIGHBOR_DECAY_HALF_LIFE_DAYS
    )
    neighbor_col = f"neighbor_decay_count_hl{_feat_mod.NEIGHBOR_DECAY_HALF_LIFE_DAYS}d"
    neighbor_omori = _feat_mod.compute_neighbor_omori(df, active_cells, all_days)
    history_start = df["time"].dt.floor("D").min()

    rows = []
    for clat, clon in active_cells:
        g = df_active[(df_active["cell_lat_floor"] == clat) & (df_active["cell_lon_floor"] == clon)]
        mc_cell = mc_by_cell[(clat, clon)]
        feats = _feat_mod.compute_cell_features(g, all_days, mc_cell, mag_threshold, history_start=history_start)
        feats[neighbor_col] = neighbor_activity[(clat, clon)]
        feats["omori_rate_nb"] = neighbor_omori[(clat, clon)]
        recent = feats.tail(n_lookback_days).copy()
        recent["day"] = recent.index
        recent["cell_lat"] = clat + 0.5
        recent["cell_lon"] = clon + 0.5
        recent["mc_cell"] = mc_cell
        rows.append(recent)

    live = pd.concat(rows, axis=0).drop(columns=_TARGET_COLS, errors="ignore")
    doy = live["day"].dt.dayofyear
    live["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    live["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    live = live.reset_index(drop=True)
    seq = _feat_mod.daily_sequence_array(df, list(active_cells), all_days, mag_threshold)
    _cache["sequences"] = (seq, all_days[0], [a + 0.5 for a, _ in active_cells], [b + 0.5 for _, b in active_cells])
    return live, asof_date


def _expand_horizons(today_df):
    """Repeat each cell's today-row once per horizon_day in
    1..FORECAST_HORIZON_DAYS, adding `horizon_day` as a feature. This is
    the piece that makes the dashboard's slider genuinely dynamic: the
    trained model reads horizon_day like any other feature, so the SAME
    underlying rolling-window snapshot produces a different, learned
    probability for "risk by tomorrow" vs. "risk by day 7" instead of the
    single fixed-window answer the old single-horizon target could give."""
    frames = []
    for h in range(1, FORECAST_HORIZON_DAYS + 1):
        f = today_df.copy()
        f["horizon_day"] = h
        frames.append(f)
    return pd.concat(frames, axis=0, ignore_index=True)


def _magnitude_estimate(live_df):
    """Per-row Gutenberg-Richter magnitude readout, conditional on a
    >=MAG_THRESHOLD event occurring (see scripts/04_feature_engineering.py's
    "MAGNITUDE ESTIMATE" docstring section) - NOT a point prediction.
    Prefers b_value_90d (more responsive to recent activity), falls back to
    b_value_365d, then to a fixed global default when both are NaN (too few
    qualifying events in either window). Returns a DataFrame with
    mag_likely (50% exceedance - "most likely around here") and
    mag_severe (10% exceedance - "could reach this in a worse-case
    scenario")."""
    b = live_df["b_value_90d"].where(
        live_df["b_value_90d"].notna(), live_df["b_value_365d"]
    )
    b = b.fillna(_feat_mod.DEFAULT_B_VALUE).clip(lower=0.3)  # guard against a degenerate near-zero b
    mag_likely = _feat_mod.magnitude_quantile(b.to_numpy(), MAG_THRESHOLD, 0.5)
    mag_severe = _feat_mod.magnitude_quantile(b.to_numpy(), MAG_THRESHOLD, 0.1)
    return pd.DataFrame({"mag_likely": mag_likely, "mag_severe": mag_severe}, index=live_df.index)


def _check_model_matches_schema(key, model, feature_cols):
    """Fail early and legibly if a model on disk was fit on a different
    feature set than 05_feature_columns.json declares. Without this, the
    mismatch only surfaces deep inside predict_proba as sklearn's
    "feature names unseen at fit time" - which says nothing about the
    actual cause (stage 05's artifacts being from two different runs) or
    the fix. Stage 05 now writes all its artifacts together at the end so
    this shouldn't happen, but a half-finished or interrupted training run
    is exactly when a clear message matters most."""
    fitted_on = getattr(model, "feature_names_in_", None)
    if fitted_on is None:
        return  # model didn't record feature names (e.g. fit on a bare array) - nothing to check
    missing = [c for c in feature_cols if c not in set(fitted_on)]
    extra = [c for c in fitted_on if c not in set(feature_cols)]
    if missing or extra:
        raise RuntimeError(
            f"Model '{key}' ({MODEL_KEYS.get(key, (None, key))[1]}) was trained on a different feature set than "
            f"05_feature_columns.json declares.\n"
            f"  Declared but not in the model: {missing}\n"
            f"  In the model but not declared: {extra}\n"
            f"This means outputs/05_models/ holds artifacts from two different training runs - "
            f"usually because stage 05 is still running, or was interrupted partway.\n"
            f"Fix: re-run `py -3.14 05_train_models.py` from scripts/ and let it finish "
            f"(it writes every artifact at the end, so the directory stays self-consistent)."
        )


def _load_model_artifacts():
    with open(MODELS_DIR / "05_feature_columns.json", encoding="utf-8") as f:
        feat_info = json.load(f)
    feature_cols = feat_info["feature_columns"]
    # base_columns = the horizon-independent inputs the imputer was fit on
    # (stage 05 adds horizon_day separately - see scripts/common.py)
    base_cols = feat_info["base_columns"]
    nan_source_cols = feat_info["nan_indicator_source_columns"]
    imputer = joblib.load(MODELS_DIR / "05_imputer.pkl")

    models = {}
    for key, (_, fname) in MODEL_KEYS.items():
        path = MODELS_DIR / fname
        if path.exists():
            model = _registry.load_model(MODELS_DIR, _REGISTRY[key]) if key in _REGISTRY else joblib.load(path)
            _check_model_matches_schema(key, model, feature_cols)
            models[key] = model
    return feature_cols, base_cols, nan_source_cols, imputer, models


def _load_calibrators():
    """{model key: calibrator dict} for every model with a
    05_calibrator_<key>.json; a model without one is shown uncalibrated."""
    cals = {}
    for key in MODEL_KEYS:
        path = MODELS_DIR / f"05_calibrator_{key}.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                cals[key] = json.load(f)
    return cals


_FEATURE_COLS, _BASE_COLS, _NAN_SOURCE_COLS, _IMPUTER, _MODELS = _load_model_artifacts()
_CALIBRATORS = _load_calibrators()


class _ZeroSequences:
    """Stand-in sequence store for rows with no live activity history
    (e.g. hand-built rows): every day of the window is quiet."""

    def windows(self, wide):
        import deep_models
        return np.zeros((len(wide), deep_models.SEQ_DAYS, len(deep_models.SEQ_CHANNELS)), dtype=np.float32)


def _sequence_store():
    seq = _cache.get("sequences")
    if seq is None:
        return _ZeroSequences()
    import deep_models
    arr, day0, lat, lon = seq
    return deep_models.SequenceStore(arr=arr, day0=day0, cell_lat=lat, cell_lon=lon)


def _predict_all_models(live_df):
    """Every registered model's CALIBRATED P(event by horizon_day) for each
    row of live_df (which carries a horizon_day column): the model predicts
    all 7 horizons for the row's features through scripts/model_registry.py
    - exactly stage 06's code path (missing-indicator + median impute fit on
    train, the model's horizon handling, its calibration map) - and the
    row's own horizon is picked out."""
    prep = (_BASE_COLS, _NAN_SOURCE_COLS, _IMPUTER, _FEATURE_COLS)
    h_idx = live_df["horizon_day"].to_numpy().astype(int) - 1
    store = _sequence_store() if any(e["kind"] == "multihorizon_nn" for e in _REGISTRY.values()) else None
    proba = {}
    for key, model in _MODELS.items():
        entry = _REGISTRY[key]
        raw = _registry.predict_cumulative(entry, model, live_df, prep, store)
        cal = _registry.calibrated(_CALIBRATORS.get(key), raw)
        proba[key] = cal[np.arange(len(live_df)), h_idx]
    return proba


def _refresh_cache():
    today_df, asof_date = _compute_live_features()
    expanded = _expand_horizons(today_df)
    proba = _predict_all_models(expanded)
    mag = _magnitude_estimate(expanded)

    out = expanded[["horizon_day", "cell_lat", "cell_lon"] + FEATURE_DISPLAY_COLS].copy()
    for key in MODEL_KEYS:
        out[f"proba_{key}"] = proba.get(key, np.nan)
    out["mag_likely"] = mag["mag_likely"]
    out["mag_severe"] = mag["mag_severe"]
    out = out.replace({np.nan: None})

    _cache["forecast_df"] = out
    _cache["asof_date"] = asof_date


def get_forecast(horizon_day=1, force_refresh=False):
    """Cached: (day_df, asof_date, horizon_end_date). day_df has one row per
    active cell for the selected horizon_day, with cell_lat/cell_lon,
    display features, a probability column per model key, and a
    Gutenberg-Richter magnitude readout (mag_likely/mag_severe). All rows
    come from a SINGLE today-feature-snapshot (asof_date) - horizon_day
    (1..FORECAST_HORIZON_DAYS) selects which "risk by day N" question the
    model answers about that same snapshot, which is what makes moving the
    slider produce genuinely different numbers (see module docstring)."""
    with _lock:
        if _cache["forecast_df"] is None or force_refresh:
            _refresh_cache()

        horizon_day = max(1, min(int(horizon_day), FORECAST_HORIZON_DAYS))

        day_df = _cache["forecast_df"]
        day_df = day_df[day_df["horizon_day"] == horizon_day].drop(columns=["horizon_day"]).reset_index(drop=True)
        asof_date = _cache["asof_date"]
        horizon_end_date = asof_date + pd.Timedelta(days=horizon_day)

        return day_df, asof_date, horizon_end_date


def get_recent_significant_quakes(days=30, min_mag=4.5):
    catalog_path = PROCESSED_DIR / "03_cleaned_catalog.csv"
    df = pd.read_csv(catalog_path)
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True)
    cutoff = df["time"].max() - pd.Timedelta(days=days)
    recent = df[(df["time"] >= cutoff) & (df["mag"] >= min_mag)]
    recent = recent[["time", "latitude", "longitude", "depth", "mag", "place"]]
    recent = recent.sort_values("time", ascending=False)
    recent["time"] = recent["time"].astype(str)
    return recent.replace({np.nan: None}).to_dict(orient="records")


def get_model_metrics():
    with open(METRICS_DIR / "06_evaluation_metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(METRICS_DIR / "06_best_model.json", encoding="utf-8") as f:
        best = json.load(f)
    return {"metrics": metrics, "best_model": best["best_model"], "justification": best["justification"]}


def model_display_names():
    return {key: name for key, (name, _) in MODEL_KEYS.items()}
