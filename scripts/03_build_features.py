#!/usr/bin/env python3
"""
03_build_features.py

Builds the spatio-temporal binary-classification feature matrix used by
stages 04-07, from the cleaned catalog produced by stage 02.

--------------------------------------------------------------------------
TARGET DEFINITION (read this before touching the modeling stages)
--------------------------------------------------------------------------
The project proposal specifies binary classifiers but leaves the exact
forecasting target open. This script implements a standard spatio-temporal
"sliding daily forecast" formulation used widely in short-term operational
earthquake forecasting research:

  Catalog:
    USGS ComCat, all magnitudes, 2025-01-01 to the latest stage-01 fetch.
    Completeness varies strongly between regions (dense regional networks
    report down to ~M1, elsewhere the catalog is complete only from about
    M4-4.5), which is why per-cell completeness (mc_cell) is a feature and
    why the target-magnitude features below count only M >= MAG_THRESHOLD.

  Spatial grid:
    1 deg x 1 deg lat/lon cells (cell_lat/cell_lon = floor(latitude/longitude),
    reported here as the cell centroid, floor + 0.5). Restricted to
    "active" cells with >= MIN_EVENTS_PER_CELL (50) events, decided
    CAUSALLY (active_cell_table):
      - cells with >= 50 events by forecast_data.TRAIN_END (end of training) are
        modelled from their warm-up onward; this uses training data only;
      - any other cell JOINS on the day its cumulative count reaches 50,
        with no rows before that day.
    Earlier versions counted events over the WHOLE catalog, so whether a
    cell was modelled at all depended on events in the validation/test
    period (selection leakage: a cell that became active during the test
    period was included because of that future activity). A fixed list
    frozen at the end of training would avoid the leak but could never
    follow a NEW sequence in a previously quiet cell - which, for an early-
    warning map, is exactly what must appear. With causal entry the live
    dashboard applies the same rule to today's catalog. Inactive cells
    (mostly ocean/aseismic land with only 1-2 incidental events) are
    excluded: there isn't enough history in them to compute a meaningful
    rolling seismicity rate or b-value, and their forecast would be a
    trivial always-zero prediction. Including them would balloon the sample
    count ~60x for near-zero information gain and would badly dilute the
    positive class.

  Temporal resolution:
    Daily. For every active cell, one forecast-origin row per calendar day
    (--origin-stride N would keep every N-th day only, a memory option for
    much longer catalogs; it is aligned to a fixed epoch so every cell has
    the same origin days). Two trims: (a) a warm-up period per cell (see
    below) and (b) the last FORECAST_HORIZON_DAYS days of the catalog, which
    have no complete future window to label.

  Forecast horizon - MULTI-HORIZON, not a single fixed window:
    Earlier versions of this script emitted exactly one label per (cell,
    day): "does an event happen anywhere in the next 7 days". That has a
    real problem for a *forecast dashboard*: a single 7-day-window model
    has no way to say anything different about "risk by tomorrow" vs.
    "risk by day 7" - there's only one number, so a "7-day-ahead slider"
    built on top of it can only ever replay the SAME probability at every
    position (the dashboard was doing this - see webapp/inference.py's
    history before this change).

    This script now labels EVERY horizon_day in 1..FORECAST_HORIZON_DAYS
    (7) for every (cell, day) row - i.e. each (cell, day) row is expanded
    into FORECAST_HORIZON_DAYS output rows, one per horizon_day, with:
      target(cell, day, horizon_day) = 1 if >=1 event with magnitude >=
        MAG_THRESHOLD occurs in cell c during (day, day+horizon_day];
        else 0.
    `horizon_day` is then just another input feature (1..7) alongside the
    rolling-window features. (Storage: the matrix keeps one row per
    (cell, origin day) with seven label columns target_h1..target_h7 and is
    expanded per horizon_day when it is used - see scripts/forecast_data.py.) A single model trained this way can (and, per
    stage 05's per-horizon breakdown, does) learn that near-term risk right
    after a burst of activity is elevated relative to the far end of the
    window - the real, physically-motivated signal is short-term aftershock
    decay (Omori's law): a sequence that just started is likelier to produce
    another event *soon* than a quiet cell is to suddenly produce one on
    exactly day 7. That is precisely the day-to-day variation a fixed
    single-window model structurally cannot express.

    7 remains the max horizon for the reasons below (matches "forecast
    output -> early warning alert" in the pipeline spec: a rolling 7-day
    outlook is the standard operational cadence for short-term regional
    hazard advisories - long enough to average out daily noise in a sparse
    catalog, short enough to stay "early warning"-relevant).

  Label (single-horizon_day slice, e.g. horizon_day=7 - equivalent to the
  original single-window label):
    For (cell c, day t): y=1 if >=1 event with magnitude >= MAG_THRESHOLD
    occurs in cell c during (t, t+7] (strictly after t - no leakage: features
    at day t use only information available by the end of day t). y=0
    otherwise.

  Magnitude threshold (MAG_THRESHOLD = 4.5):
    M4.5 is a standard "moderately damaging / broadly felt" cutoff in
    operational seismology and is commonly used as the significant-event
    threshold in short-term forecasting studies. It was chosen over M5.0
    empirically as well as conventionally: over the cleaned catalog there
    are 13,857 M>=4.5 events (5.9% of all events) vs 3,525 M>=5.0 events
    (1.5%). At the (cell, day) sample granularity this yields a workable
    ~15-20% positive rate for the 7-day-ahead label; M5.0 would push the
    positive rate down into the low single digits given only ~20 months of
    catalog, which would leave too few positive examples per
    TimeSeriesSplit fold for GridSearchCV to tune reliably. M5.0 is left
    available via --mag-threshold for a sensitivity run.

  Warm-up / cold start:
    A cell's rows only start once it has accumulated >= WARMUP_MIN_EVENTS
    (5) historical events (as of that day) - before that there isn't enough
    history for the rolling-window features to mean anything. Even after
    warm-up, rolling stats for a cell's early rows are estimated from a
    short history and are noisier than later rows once the trailing windows
    (up to 365 days) fill up - this is a known limitation of any
    fixed-length trailing-window scheme on a young catalog and is called
    out again in the README.

  FLAG TO THE USER: this is one reasonable, standard formulation, not the
  only one. If the real interest is a specific well-studied region (e.g.
  California, Japan) rather than global coverage, a finer grid (0.1-0.5 deg)
  with a shorter horizon would likely forecast better and be more directly
  comparable to published regional models (e.g. ETAS-style short-term
  models). The global/1-degree/7-day choice here maximizes usable positive
  examples given the ~20-month catalog window available.

--------------------------------------------------------------------------
FEATURES
--------------------------------------------------------------------------
See outputs/03_features/03_data_dictionary.csv (written by this script) for
the full, authoritative column-by-column description. Categories:
  - Time-based:      rolling event counts (7/30/90/365d), days since last
                      event in cell, cyclical day-of-year encoding.
  - Magnitude-based:  rolling mean/max magnitude (7/30/90/365d), Gutenberg-
                      Richter b-value (Aki/Utsu MLE, 90d & 365d trailing
                      windows) per spatial cell.
  - Energy-based:     log10 rolling radiated-seismic-energy sum (7/30/90/
                      365d), via the Gutenberg-Richter energy-magnitude
                      relation log10(E_joules) = 1.5*mag + 4.8.
  - Recency-weighted: exponentially decayed running count/energy
                      (DECAY_HALF_LIVES_DAYS, see decayed_cumulative_sum).
                      Added alongside the flat rolling windows above, not
                      instead of them: a fixed w-day window weighs every
                      event inside it equally and drops to exactly zero
                      weight the instant it exits the window, so two
                      windows one day apart usually share ~(w-1)/w of the
                      same events and look nearly identical - the model
                      under-reacts to "something just happened". A decay
                      feature weighs every event *forever*, just fading
                      out smoothly, so a burst in the last few days shows
                      up immediately and distinctly rather than being
                      diluted equally across a 90- or 365-day average.
  - Spatial:          cell centroid (lat/lon), per-cell completeness
                      magnitude (Mc), per-cell historical event count as of
                      day t (seismicity "maturity" of the cell).
  - Target-magnitude history : the
                      counts above are of ALL catalog events (M >= 2.5), so
                      in dense regional networks they mostly measure
                      network sensitivity. sig_count_{7,30,365}d,
                      days_since_last_sig and sig_rate_hist count only
                      target-magnitude (>= MAG_THRESHOLD) events.
  - Cell priors:      cell_hit_rate_h1 / cell_hit_rate_h7 = the fraction of
                      this cell's past days that were followed by a
                      target event within 1 / 7 days - the cell's own
                      climatological answer to the forecast question.
                      Causal: a day's outcome only counts once its window
                      has closed (day + h <= t), so no future information
                      enters, and it can be computed live.
  - Omori intensity:  omori_rate_own / omori_rate_nb = sum over the last
                      year's M >= OMORI_M_REF events of
                      10^(OMORI_ALPHA (M - OMORI_M_REF)) (dt + OMORI_C)^-OMORI_P
                      in the cell / its 8 neighbours - the Omori-Utsu
                      aftershock rate with Utsu productivity, i.e. the
                      triggering term of an ETAS model. Fixed generic
                      constants (alpha = 1, p = 1.1, c = 0.05 day), not
                      fit to this data, so the feature carries no
                      information from any split.
  - Depth:            mean_depth_365d - deep (intermediate-depth) events
                      produce far fewer aftershocks than shallow crustal
                      ones.
  - Spatio-temporal:  neighbor_decay_count_hl3d - the same short-half-life
                      decay idea, but summed over the cell's 8 surrounding
                      1x1 degree cells (Moore neighborhood) rather than the
                      cell itself. cell_lat/cell_lon alone only ever tell a
                      model *where* a cell is as a static label; this
                      feature tells it *what is currently happening next
                      door* - real earthquake sequences cluster and
                      migrate across neighboring territory (aftershock
                      migration), which a model trained purely on each
                      cell's own independent history cannot see at all.

--------------------------------------------------------------------------
MAGNITUDE ESTIMATE (given that a forecasted event occurs)
--------------------------------------------------------------------------
The classifier above only ever answers "will a significant (>=MAG_THRESHOLD)
event happen" - it is not a magnitude regressor, and a single deterministic
magnitude number ("it will be M5.3") is not something any short-term
forecasting method can honestly produce. What IS well-founded is the
conditional magnitude *distribution* of such an event, given the
Gutenberg-Richter law each cell's b_value_{90,365}d features already
estimate: for magnitudes m >= MAG_THRESHOLD,
    P(M >= m | an event with M >= MAG_THRESHOLD occurs) = 10 ** (-b * (m - MAG_THRESHOLD))
`magnitude_exceedance_prob` computes this; `magnitude_quantile` inverts it
(given a probability, what magnitude has exactly that much chance of being
exceeded) so a consumer can report e.g. "most likely ~M4.8, could reach
M6.1 in a 1-in-10 scenario" instead of a single point value. Used by
webapp/inference.py for the dashboard's per-cell magnitude readout.

Input:  ../outputs/02_processed/02_cleaned_catalog.csv
Output: ../outputs/03_features/03_feature_matrix.parquet   (wide: one row per (cell, origin day))
        ../outputs/03_features/03_daily_sequences.npz      (raw daily activity per cell, for the GRU model)
        ../outputs/03_features/03_active_cells.csv          (modelled cells + their Mc; read by the web app)
        ../outputs/03_features/03_data_dictionary.csv
        ../outputs/03_features/03_feature_engineering_report.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.signal import lfilter

import forecast_data

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

GRID_SIZE_DEG = 1.0
MIN_EVENTS_PER_CELL = 50       # active-cell threshold
WARMUP_MIN_EVENTS = 5          # per-cell warm-up before a row is emitted
MIN_EVENTS_FOR_B = 10          # min qualifying events for a b-value to be trusted
FORECAST_HORIZON_DAYS = forecast_data.FORECAST_HORIZON_DAYS
ORIGIN_STRIDE_DAYS = 1         # forecast-origin row every day (see docstring, "Temporal resolution")
STRIDE_EPOCH = pd.Timestamp("2000-01-01", tz="UTC")
CELLS_PER_WRITE = 100          # parquet row group = this many cells (bounds memory)
COUNT_WINDOWS = [7, 30, 90, 365]
B_VALUE_WINDOWS = [90, 365]
MC_CORRECTION = 0.2            # MAXC + 0.2 (Wiemer & Wyss, 2000)
UTSU_CORRECTION = 0.05         # half the 0.1-mag binning width (Utsu, 1965)
DEFAULT_B_VALUE = 1.0          # global Gutenberg-Richter average, used as a fallback when a
                                # cell's own b_value_{90,365}d is NaN (too few qualifying events)

# Recency-weighted (exponential decay) features, added alongside the flat
# rolling windows above - see the module docstring's FEATURES section for
# why. 3d = "prioritize the last week", 10d = "prioritize the last month"
# (0.5**(30/10) = 0.125 weight remaining at 30 days - still meaningfully
# decayed by then, not flat like a rolling window).
DECAY_HALF_LIVES_DAYS = [3, 10]
# Half-life used for the neighbor-cell spatial feature specifically: short,
# because "is a cluster actively spreading into this cell's neighborhood
# right now" is inherently a last-few-days question, not a last-month one.
NEIGHBOR_DECAY_HALF_LIFE_DAYS = 3
NEIGHBOR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# Target-magnitude history / cell priors / Omori intensity / depth (see docstring)
SIG_COUNT_WINDOWS = [7, 30, 365]
HIT_RATE_HORIZONS = [1, 7]
OMORI_M_REF = 4.0              # events below this do not enter the Omori sum
OMORI_ALPHA = 1.0              # Utsu productivity exponent (generic value)
OMORI_P = 1.1                  # Omori-Utsu decay exponent (generic value)
OMORI_C = 0.05                 # Omori-Utsu c, days
OMORI_KERNEL_DAYS = 365


def energy_joules(mag):
    # Gutenberg-Richter energy-magnitude relation (radiated seismic energy, joules)
    return 10 ** (1.5 * mag + 4.8)


def decayed_cumulative_sum(daily_values, half_life_days):
    """Exponentially recency-weighted running sum: decayed[t] = daily_values[t]
    + decay_factor*decayed[t-1], decay_factor = 0.5**(1/half_life_days).
    A day half_life_days ago retains half its original weight, one
    2*half_life_days ago a quarter, and so on forever - unlike a rolling
    window, no event is ever weighted exactly zero, it just fades out
    smoothly. This is what actually makes two nearby days' snapshots look
    meaningfully different when there's been a recent burst of activity,
    rather than nearly identical because two long fixed windows one day
    apart still share almost all the same events."""
    decay_factor = 0.5 ** (1.0 / half_life_days)
    values = np.asarray(daily_values, dtype=float)
    # first-order IIR filter y[t] = x[t] + decay_factor * y[t-1] (same recursion, vectorised)
    return lfilter([1.0], [1.0, -decay_factor], values)


def omori_kernel(n_days=OMORI_KERNEL_DAYS):
    """Weight of an event `lag` days before the origin day (event placed at
    mid-day, origin at end of day): (lag + 0.5 + c)^-p."""
    return (np.arange(n_days) + 0.5 + OMORI_C) ** (-OMORI_P)


def omori_rate(daily_productivity):
    """Causal convolution of a daily productivity series sum 10^(alpha (M -
    M_ref)) with the Omori kernel: the aftershock-rate proxy at the end of
    each day from the last OMORI_KERNEL_DAYS days' events."""
    x = np.asarray(daily_productivity, dtype=float)
    return np.convolve(x, omori_kernel())[:len(x)]


def daily_productivity(events, all_days):
    """Per-day sum of 10^(alpha (M - M_ref)) over events with M >= M_ref."""
    ev = events[events["mag"] >= OMORI_M_REF]
    w = 10.0 ** (OMORI_ALPHA * (ev["mag"] - OMORI_M_REF))
    return w.groupby(ev["time"].dt.floor("D")).sum().reindex(all_days, fill_value=0.0).to_numpy()


def compute_neighbor_omori(df, active_cells, all_days):
    """{(cell_lat_floor, cell_lon_floor): omori_rate array} summed over each
    active cell's 8 neighbours (Moore neighbourhood), from the full catalog -
    same construction as compute_neighbor_decay_activity."""
    candidate_cells = {(clat + dlat, clon + dlon) for clat, clon in active_cells for dlat, dlon in NEIGHBOR_OFFSETS}
    by_cell = {}
    strong = df[df["mag"] >= OMORI_M_REF]
    for (clat, clon), g in strong.groupby(["cell_lat_floor", "cell_lon_floor"]):
        if (clat, clon) in candidate_cells:
            by_cell[(clat, clon)] = omori_rate(daily_productivity(g, all_days))
    result = {}
    for clat, clon in active_cells:
        total = np.zeros(len(all_days))
        for dlat, dlon in NEIGHBOR_OFFSETS:
            series = by_cell.get((clat + dlat, clon + dlon))
            if series is not None:
                total += series
        result[(clat, clon)] = total
    return result


def daily_sequence_array(df, active_cells, all_days, mag_threshold):
    """(n_cells, n_days, 5) float32 array of raw daily activity per active
    cell - log1p(event count), max magnitude (0 if none), target-magnitude
    count, log10(1 + radiated energy), log1p(event count in the 8
    neighbouring cells) - the input sequence of deep_models.py's GRU model.
    Same channels as deep_models.SEQ_CHANNELS."""
    day_index = pd.Series(np.arange(len(all_days)), index=all_days)
    ev = df[(df["time"] >= all_days[0]) & (df["time"] < all_days[-1] + pd.Timedelta(days=1))].copy()
    ev["d"] = day_index.reindex(ev["time"].dt.floor("D")).to_numpy()
    ev["energy"] = energy_joules(ev["mag"])
    ev["sig"] = (ev["mag"] >= mag_threshold).astype(float)
    agg = ev.groupby(["cell_lat_floor", "cell_lon_floor", "d"]).agg(
        n=("mag", "size"), mx=("mag", "max"), sig=("sig", "sum"), e=("energy", "sum"))
    counts = {}
    for (clat, clon, d), n in agg["n"].items():
        counts.setdefault((clat, clon), {})[d] = n
    arr = np.zeros((len(active_cells), len(all_days), 5), dtype=np.float32)
    present = set(agg.index.droplevel(2))
    for i, (clat, clon) in enumerate(active_cells):
        if (clat, clon) in present:
            sub = agg.loc[(clat, clon)]
            d = sub.index.to_numpy()
            arr[i, d, 0] = np.log1p(sub["n"].to_numpy())
            arr[i, d, 1] = sub["mx"].to_numpy()
            arr[i, d, 2] = sub["sig"].to_numpy()
            arr[i, d, 3] = np.log10(1.0 + sub["e"].to_numpy())
        nb = np.zeros(len(all_days))
        for dlat, dlon in NEIGHBOR_OFFSETS:
            for d, n in counts.get((clat + dlat, clon + dlon), {}).items():
                nb[d] += n
        arr[i, :, 4] = np.log1p(nb)
    return arr


def compute_neighbor_decay_activity(df, active_cells, all_days, half_life_days):
    """{(cell_lat_floor, cell_lon_floor): decayed daily count array} - for
    each ACTIVE cell, the exponentially decayed running event count of its
    8 surrounding 1x1 degree cells (Moore neighborhood), NOT the cell
    itself. Computed from the FULL catalog (not just active cells) since a
    geographically real neighbor can matter here even if it doesn't clear
    the active-cell event threshold on its own. Counts only (no magnitude/
    energy) - the signal that matters is "is something happening nearby
    right now", not full per-neighbor seismicity statistics."""
    candidate_cells = set()
    for clat, clon in active_cells:
        for dlat, dlon in NEIGHBOR_OFFSETS:
            candidate_cells.add((clat + dlat, clon + dlon))

    decayed_by_cell = {}
    for (clat, clon), g in df.groupby(["cell_lat_floor", "cell_lon_floor"]):
        if (clat, clon) not in candidate_cells:
            continue
        daily_count = g.groupby(g["time"].dt.floor("D")).size().reindex(all_days, fill_value=0)
        decayed_by_cell[(clat, clon)] = decayed_cumulative_sum(daily_count.to_numpy(), half_life_days)

    n_days = len(all_days)
    result = {}
    for clat, clon in active_cells:
        total = np.zeros(n_days)
        for dlat, dlon in NEIGHBOR_OFFSETS:
            neighbor_series = decayed_by_cell.get((clat + dlat, clon + dlon))
            if neighbor_series is not None:
                total += neighbor_series
        result[(clat, clon)] = total
    return result


def magnitude_exceedance_prob(b_value, base_mag, m):
    """Gutenberg-Richter conditional exceedance probability: P(M >= m | an
    event with M >= base_mag occurs), for m >= base_mag. b_value and m may
    be arrays (broadcasts elementwise)."""
    return 10.0 ** (-np.asarray(b_value) * (np.asarray(m) - base_mag))


def magnitude_quantile(b_value, base_mag, exceed_prob):
    """Inverse of magnitude_exceedance_prob: the magnitude m for which
    P(M >= m | event) == exceed_prob exactly (0 < exceed_prob <= 1)."""
    return base_mag - np.log10(np.asarray(exceed_prob)) / np.asarray(b_value)


def active_cell_table(df, static_end, min_events=MIN_EVENTS_PER_CELL):
    """Causal active-cell rule (see docstring "Spatial grid"). df needs
    time / mag / cell_lat_floor / cell_lon_floor. static_end: tz-aware
    timestamp, exclusive (start of the day after the training period).
    Returns one row per cell with
      kind       "static" (>= min_events before static_end) or "joined"
      entry_day  NaT for static cells; otherwise the day the cell's
                 cumulative count reached min_events (rows start there)
      mc_cell    MAXC completeness from events before static_end (static)
                 or up to and including entry_day (joined) - never later
                 events."""
    df = df.sort_values("time")
    keys = ["cell_lat_floor", "cell_lon_floor"]
    static = df[df["time"] < static_end]
    static_counts = static.groupby(keys).size()
    static_cells = set(static_counts[static_counts >= min_events].index)
    rows = []
    for (clat, clon), mags in static.groupby(keys)["mag"]:
        if (clat, clon) in static_cells:
            rows.append({"cell_lat_floor": clat, "cell_lon_floor": clon, "kind": "static", "entry_day": pd.NaT,
                         "mc_cell": maxc_completeness_magnitude(mags.to_numpy()),
                         "n_events_at_entry": int(len(mags))})
    all_counts = df.groupby(keys).size()
    for clat, clon in all_counts[all_counts >= min_events].index:
        if (clat, clon) in static_cells:
            continue
        g = df[(df["cell_lat_floor"] == clat) & (df["cell_lon_floor"] == clon)]
        entry_day = g["time"].iloc[min_events - 1].floor("D")
        upto = g[g["time"] < entry_day + pd.Timedelta(days=1)]
        rows.append({"cell_lat_floor": clat, "cell_lon_floor": clon, "kind": "joined", "entry_day": entry_day,
                     "mc_cell": maxc_completeness_magnitude(upto["mag"].to_numpy()),
                     "n_events_at_entry": int(len(upto))})
    out = pd.DataFrame(rows, columns=["cell_lat_floor", "cell_lon_floor", "kind", "entry_day", "mc_cell",
                                      "n_events_at_entry"])
    out["entry_day"] = pd.to_datetime(out["entry_day"], utc=True)
    out["cell_lat"] = out["cell_lat_floor"] + 0.5
    out["cell_lon"] = out["cell_lon_floor"] + 0.5
    return out.sort_values(keys).reset_index(drop=True)


def maxc_completeness_magnitude(mags):
    """Maximum-curvature estimate of the completeness magnitude Mc for one cell,
    computed once from its full history (Wiemer & Wyss, 2000), + the standard
    +0.2 correction for the MAXC method's tendency to underestimate Mc."""
    rounded = np.round(mags / 0.1) * 0.1
    mode = pd.Series(rounded).value_counts().idxmax()
    return round(float(mode) + MC_CORRECTION, 2)


def compute_cell_features(g, all_days, mc_cell, mag_threshold, history_start=None):
    """g: this cell's raw events (rows), already filtered to this cell.
    Returns a fully-populated daily feature frame for this one cell over
    `all_days`.

    `all_days` may start after the cell's first event (the live dashboard
    passes only the last ~400 days, to avoid recomputing 26 years of daily
    history per request). Expanding quantities (historical_event_count,
    days_since_last_event) are then offset by the events before
    all_days[0], so they come out identical. Trailing windows (<= 365 days)
    and the exponential decays (half-life <= 10 days: weight < 1e-10 after
    a year) are exact as long as all_days starts >= 1 year before the rows
    actually used.

    `history_start` (default all_days[0]) is the first day of the catalog:
    the target-magnitude history and cell priors (sig_*, cell_hit_rate_*)
    are computed on one daily series from there, so they too come out
    identical whatever window all_days covers."""
    g = g.copy()
    g["day"] = g["time"].dt.floor("D")
    history_start = all_days[0] if history_start is None else history_start
    hist_days = pd.date_range(min(history_start, all_days[0]), all_days[-1], freq="D", tz="UTC")
    sig_hist = (g["mag"] >= mag_threshold).groupby(g["day"]).sum().reindex(hist_days, fill_value=0).astype(float)
    before = g[g["day"] < all_days[0]]
    prior_count = float(len(before))
    prior_last_day = before["day"].max() if len(before) else pd.NaT
    g = g[g["day"] >= all_days[0]]
    g["energy"] = energy_joules(g["mag"])
    g["is_qualifying_for_b"] = g["mag"] >= mc_cell
    g["is_significant"] = (g["mag"] >= mag_threshold).astype(int)
    g["qual_mag"] = g["mag"].where(g["is_qualifying_for_b"], 0.0)

    daily = g.groupby("day").agg(
        count=("mag", "size"),
        sum_mag=("mag", "sum"),
        max_mag=("mag", "max"),
        sum_energy=("energy", "sum"),
        qual_count=("is_qualifying_for_b", "sum"),
        qual_summag=("qual_mag", "sum"),
        sig_count=("is_significant", "sum"),
        sum_depth=("depth", "sum"),
    )
    daily = daily.reindex(all_days)
    for col in ["count", "sum_mag", "sum_energy", "qual_count", "qual_summag", "sig_count", "sum_depth"]:
        daily[col] = daily[col].fillna(0.0)
    # max_mag stays NaN on no-event days (correct: "no max" is not 0)

    out = pd.DataFrame(index=all_days)

    for w in COUNT_WINDOWS:
        roll_count = daily["count"].rolling(w, min_periods=1).sum()
        roll_summag = daily["sum_mag"].rolling(w, min_periods=1).sum()
        roll_energy = daily["sum_energy"].rolling(w, min_periods=1).sum()
        out[f"rolling_count_{w}d"] = roll_count
        out[f"rolling_mean_mag_{w}d"] = (roll_summag / roll_count.replace(0, np.nan))
        out[f"rolling_max_mag_{w}d"] = daily["max_mag"].rolling(w, min_periods=1).max()
        out[f"log_energy_{w}d"] = np.log10(roll_energy + 1.0)

    for hl in DECAY_HALF_LIVES_DAYS:
        decayed_count = decayed_cumulative_sum(daily["count"], hl)
        decayed_energy = decayed_cumulative_sum(daily["sum_energy"], hl)
        out[f"decay_count_hl{hl}d"] = decayed_count
        out[f"decay_log_energy_hl{hl}d"] = np.log10(decayed_energy + 1.0)

    for w in B_VALUE_WINDOWS:
        roll_qcount = daily["qual_count"].rolling(w, min_periods=1).sum()
        roll_qsummag = daily["qual_summag"].rolling(w, min_periods=1).sum()
        mean_mag_qual = roll_qsummag / roll_qcount.replace(0, np.nan)
        b_val = np.log10(np.e) / (mean_mag_qual - (mc_cell - UTSU_CORRECTION))
        b_val = b_val.where(roll_qcount >= MIN_EVENTS_FOR_B)
        out[f"b_value_{w}d"] = b_val
        out[f"b_value_{w}d_n_events"] = roll_qcount

    # days since last event in cell (inter-event-time proxy)
    had_event = daily["count"] > 0
    last_event_day = pd.Series(np.where(had_event, all_days, pd.NaT), index=all_days)
    last_event_day = pd.to_datetime(last_event_day, utc=True)
    if pd.notna(prior_last_day):
        last_event_day.iloc[0] = last_event_day.iloc[0] if had_event.iloc[0] else prior_last_day
    last_event_day = last_event_day.ffill()
    out["days_since_last_event"] = (all_days - last_event_day).dt.days.astype("float")

    # historical event count as of day t (expanding, inclusive) -> cell "maturity"
    out["historical_event_count"] = prior_count + daily["count"].cumsum()

    # --- target-magnitude history, cell priors, Omori intensity, depth -------
    for w in SIG_COUNT_WINDOWS:
        out[f"sig_count_{w}d"] = sig_hist.rolling(w, min_periods=1).sum().reindex(all_days).to_numpy()
    sig_days = pd.Series(np.where(sig_hist > 0, hist_days, pd.NaT), index=hist_days)
    last_sig = pd.to_datetime(sig_days, utc=True).ffill()
    out["days_since_last_sig"] = (hist_days - last_sig).dt.days.astype("float").reindex(all_days).to_numpy()
    elapsed = np.arange(1, len(hist_days) + 1, dtype=float)
    out["sig_rate_hist"] = pd.Series(sig_hist.cumsum().to_numpy() / elapsed, index=hist_days).reindex(all_days).to_numpy()
    for h in HIT_RATE_HORIZONS:
        # hit[d] = 1 if a target event falls in (d, d+h]; only known at day >= d+h,
        # so the value usable on day t is the mean of hit[d] over d <= t-h
        hit = sig_hist.rolling(h, min_periods=h).sum().shift(-h).gt(0).astype(float)
        hit[sig_hist.rolling(h, min_periods=h).sum().shift(-h).isna()] = np.nan
        known = hit.shift(h)
        n_known = known.notna().cumsum()
        rate = known.fillna(0).cumsum() / n_known.replace(0, np.nan)
        out[f"cell_hit_rate_h{h}"] = rate.reindex(all_days).to_numpy()
    out["omori_rate_own"] = omori_rate(daily_productivity(g, all_days))
    out["mean_depth_365d"] = (daily["sum_depth"].rolling(365, min_periods=1).sum()
                              / daily["count"].rolling(365, min_periods=1).sum().replace(0, np.nan))

    # Multi-horizon labels: target_h{d} = 1 if >=1 significant event occurs
    # during (day, day+d], for every d in 1..FORECAST_HORIZON_DAYS - see the
    # module docstring's "Forecast horizon" section for why (this replaces
    # emitting a single fixed-window target). NaN (via min_periods=d) where
    # fewer than d future days remain in the catalog for that row; dropped
    # in main() based on the longest horizon, same as the single-window
    # version was.
    for d in range(1, FORECAST_HORIZON_DAYS + 1):
        out[f"target_h{d}"] = daily["sig_count"].rolling(d, min_periods=d).sum().shift(-d)

    return out


def main():
    p = argparse.ArgumentParser(description="Feature engineering + spatio-temporal target labeling (stage 03).")
    p.add_argument("--input", type=str, default="../outputs/02_processed/02_cleaned_catalog.csv")
    p.add_argument("--output", type=str, default=forecast_data.FEATURE_MATRIX_PATH)
    p.add_argument("--dictionary", type=str, default="../outputs/03_features/03_data_dictionary.csv")
    p.add_argument("--report", type=str, default="../outputs/03_features/03_feature_engineering_report.json")
    p.add_argument("--active-cells", type=str, default="../outputs/03_features/03_active_cells.csv")
    p.add_argument("--sequences", type=str, default="../outputs/03_features/03_daily_sequences.npz")
    p.add_argument("--origin-stride", type=int, default=ORIGIN_STRIDE_DAYS,
                   help="Emit an origin row every N days (default 1 = daily).")
    p.add_argument("--mag-threshold", type=float, default=4.5,
                   help="Magnitude threshold defining a 'significant' event for the label. Default 4.5.")
    p.add_argument("--min-events-per-cell", type=int, default=MIN_EVENTS_PER_CELL)
    p.add_argument("--static-end", type=str, default=str(forecast_data.TRAIN_END.date()),
                   help="Only events up to this date choose the active cells and each cell's Mc "
                        "(default: end of the training period, forecast_data.TRAIN_END).")
    args = p.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    dict_path = Path(args.dictionary)
    report_path = Path(args.report)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {in_path} ...")
    df = pd.read_csv(in_path, usecols=["time", "latitude", "longitude", "depth", "mag"])
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True)
    print(f"Loaded {len(df):,} rows, {df['time'].min()} -> {df['time'].max()}")

    df["cell_lat_floor"] = np.floor(df["latitude"]).astype(int)
    df["cell_lon_floor"] = np.floor(df["longitude"]).astype(int)

    static_end = pd.Timestamp(args.static_end, tz="UTC") + pd.Timedelta(days=1)
    cells_tbl = active_cell_table(df, static_end, args.min_events_per_cell)
    active_cells = pd.MultiIndex.from_frame(cells_tbl[["cell_lat_floor", "cell_lon_floor"]])
    n_active = len(active_cells)
    n_static = int((cells_tbl["kind"] == "static").sum())
    cell_counts = df.groupby(["cell_lat_floor", "cell_lon_floor"]).size()
    coverage_pct = coverage_full_pct = 100 * cell_counts.reindex(active_cells).fillna(0).sum() / len(df)
    print(f"Active cells (>= {args.min_events_per_cell} events, causal entry, {GRID_SIZE_DEG} deg grid): "
          f"{n_active} / {len(cell_counts)} cells - {n_static} active by {args.static_end}, "
          f"{n_active - n_static} joined later on the day they reached {args.min_events_per_cell} events; "
          f"covering {coverage_pct:.1f}% of all events")

    df_active = df.set_index(["cell_lat_floor", "cell_lon_floor"])
    df_active = df_active.loc[df_active.index.isin(active_cells)].reset_index()

    all_days = pd.date_range(df["time"].dt.floor("D").min(), df["time"].dt.floor("D").max(), freq="D", tz="UTC")
    print(f"Daily span: {len(all_days)} days")

    print(f"Computing neighbor-cell decayed activity (half-life {NEIGHBOR_DECAY_HALF_LIFE_DAYS}d, "
          f"Moore 8-neighborhood) - uses the FULL catalog, not just active cells...")
    neighbor_activity = compute_neighbor_decay_activity(df, active_cells, all_days, NEIGHBOR_DECAY_HALF_LIFE_DAYS)
    print("Computing neighbor-cell Omori intensity (full catalog)...")
    neighbor_omori = compute_neighbor_omori(df, active_cells, all_days)

    target_cols = forecast_data.TARGET_COLS
    ordered_cols = ["day", "cell_lat", "cell_lon", "mc_cell", "historical_event_count",
                    "days_since_last_event"]
    for w in COUNT_WINDOWS:
        ordered_cols += [f"rolling_count_{w}d", f"rolling_mean_mag_{w}d",
                          f"rolling_max_mag_{w}d", f"log_energy_{w}d"]
    for hl in DECAY_HALF_LIVES_DAYS:
        ordered_cols += [f"decay_count_hl{hl}d", f"decay_log_energy_hl{hl}d"]
    ordered_cols += [f"neighbor_decay_count_hl{NEIGHBOR_DECAY_HALF_LIFE_DAYS}d"]
    for w in B_VALUE_WINDOWS:
        ordered_cols += [f"b_value_{w}d", f"b_value_{w}d_n_events"]
    ordered_cols += [f"sig_count_{w}d" for w in SIG_COUNT_WINDOWS]
    ordered_cols += ["days_since_last_sig", "sig_rate_hist"]
    ordered_cols += [f"cell_hit_rate_h{h}" for h in HIT_RATE_HORIZONS]
    ordered_cols += ["omori_rate_own", "omori_rate_nb", "mean_depth_365d"]
    ordered_cols += ["doy_sin", "doy_cos"] + target_cols

    origin_ok = ((all_days - STRIDE_EPOCH).days % args.origin_stride) == 0
    print(f"Origin days: every {args.origin_stride} day(s) -> {int(origin_ok.sum())} of {len(all_days)} days")

    writer = None
    batch = []
    mc_report = {}
    n_rows = 0
    n_nan = pd.Series(0, index=ordered_cols, dtype="int64")
    n_pos = pd.Series(0, index=target_cols, dtype="int64")
    dropped_warmup = dropped_no_label = 0
    first_day, last_day = pd.Timestamp.max.tz_localize("UTC"), pd.Timestamp.min.tz_localize("UTC")

    def flush(batch, writer):
        part = pd.concat(batch, axis=0, ignore_index=True)
        table = pa.Table.from_pandas(part, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_path, table.schema, compression="zstd")
        writer.write_table(table)
        return writer

    for i, cell in enumerate(cells_tbl.itertuples(index=False)):
        clat, clon, mc_cell = cell.cell_lat_floor, cell.cell_lon_floor, cell.mc_cell
        in_cell = (df_active["cell_lat_floor"] == clat) & (df_active["cell_lon_floor"] == clon)
        g = df_active[in_cell]
        mc_report[f"{clat}_{clon}"] = mc_cell
        feats = compute_cell_features(g, all_days, mc_cell, args.mag_threshold, history_start=all_days[0])
        feats["cell_lat"] = clat + 0.5
        feats["cell_lon"] = clon + 0.5
        feats["mc_cell"] = mc_cell
        feats[f"neighbor_decay_count_hl{NEIGHBOR_DECAY_HALF_LIFE_DAYS}d"] = neighbor_activity[(clat, clon)]
        feats["omori_rate_nb"] = neighbor_omori[(clat, clon)]

        feats = feats[origin_ok]
        if pd.notna(cell.entry_day):   # joined after training: no rows before entry
            feats = feats[feats.index >= cell.entry_day]
        warm = feats["historical_event_count"] >= WARMUP_MIN_EVENTS
        dropped_warmup += int((~warm).sum())
        feats = feats[warm]
        # Drop based on the LONGEST horizon's label: if target_h7 is known,
        # every shorter horizon's label is too (it needs fewer future days).
        labelled = feats[f"target_h{FORECAST_HORIZON_DAYS}"].notna()
        dropped_no_label += int((~labelled).sum())
        feats = feats[labelled]

        feats.index.name = "day"
        feats = feats.reset_index()
        doy = feats["day"].dt.dayofyear
        feats["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        feats["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        for c in target_cols:
            feats[c] = (feats[c] > 0).astype(np.int8)
        feats = feats[ordered_cols]
        float_cols = [c for c in ordered_cols if c not in ["day"] + target_cols]
        feats[float_cols] = feats[float_cols].astype(np.float32)

        if len(feats):
            first_day = min(first_day, feats["day"].min())
            last_day = max(last_day, feats["day"].max())
        n_rows += len(feats)
        n_nan += feats.isna().sum()
        n_pos += feats[target_cols].sum()
        batch.append(feats)
        if len(batch) == CELLS_PER_WRITE or (i + 1) == n_active:
            writer = flush(batch, writer)
            batch = []
            print(f"  processed {i + 1}/{n_active} active cells ({n_rows:,} rows so far)")
    writer.close()

    cells_out = cells_tbl
    cells_out.to_csv(args.active_cells, index=False)
    print(f"Active-cell list written to: {Path(args.active_cells).resolve()}")

    seq = daily_sequence_array(df, list(active_cells), all_days, args.mag_threshold)
    np.savez_compressed(args.sequences, arr=seq, day0=str(all_days[0].date()),
                        cell_lat=cells_out["cell_lat"].to_numpy(), cell_lon=cells_out["cell_lon"].to_numpy())
    print(f"Daily activity sequences {seq.shape} written to: {Path(args.sequences).resolve()}")

    pos_rate_by_horizon = {h: round(float(n_pos[f"target_h{h}"] / n_rows), 4) for h in forecast_data.HORIZONS}
    pos_rate = float(n_pos.sum() / (n_rows * len(forecast_data.HORIZONS)))
    print(f"\nFeature matrix: {n_rows:,} (cell, origin day) rows x {len(ordered_cols)} columns "
          f"({len(target_cols)} label columns, one per horizon_day)")
    print(f"Dropped {dropped_warmup:,} origin rows in per-cell warm-up (< {WARMUP_MIN_EVENTS} prior events)")
    print(f"Dropped {dropped_no_label:,} origin rows with no complete {FORECAST_HORIZON_DAYS}-day future window")
    print(f"Target positive rate (M>={args.mag_threshold}+ event by horizon_day, averaged over all horizons): "
          f"{pos_rate:.4f}")
    print(f"Positive rate BY horizon_day (should increase with horizon_day - longer window, more chances): "
          f"{pos_rate_by_horizon}")
    nan_report = (n_nan / n_rows).sort_values(ascending=False)
    print("\nNaN rate per column (b-values are NaN where the cell has too few qualifying events):")
    print(nan_report[nan_report > 0].round(4).to_string())
    print(f"\nFeature matrix written to: {out_path.resolve()}")

    # --- data dictionary -----------------------------------------------------
    descriptions = {
        "day": "Forecast origin date (UTC midnight). Features use data through end of this day; target looks forward.",
        "cell_lat": f"Latitude of the {GRID_SIZE_DEG} deg grid cell centroid.",
        "cell_lon": f"Longitude of the {GRID_SIZE_DEG} deg grid cell centroid.",
        "mc_cell": "Per-cell magnitude of completeness (MAXC + 0.2 correction), static, computed from full cell history.",
        "historical_event_count": "Cumulative count of catalog events in this cell from the start of the catalog through day t (cell 'maturity').",
        "days_since_last_event": "Days since the most recent event in this cell, as of day t (inter-event-time proxy).",
        "doy_sin": "sin(2*pi*day_of_year/365.25) - cyclical seasonal encoding.",
        "doy_cos": "cos(2*pi*day_of_year/365.25) - cyclical seasonal encoding.",
    }
    for h in forecast_data.HORIZONS:
        descriptions[f"target_h{h}"] = (
            f"1 if >=1 event with magnitude >= {args.mag_threshold} occurs in this cell during (day t, day t+{h}]; "
            f"else 0. Stages 04/05 expand these into (features, horizon_day={h}) -> label examples.")
    for w in COUNT_WINDOWS:
        descriptions[f"rolling_count_{w}d"] = f"Count of events in this cell in the trailing {w}-day window ending on day t (inclusive) - seismicity rate."
        descriptions[f"rolling_mean_mag_{w}d"] = f"Mean magnitude of events in this cell in the trailing {w}-day window. NaN if no events in the window."
        descriptions[f"rolling_max_mag_{w}d"] = f"Max magnitude of events in this cell in the trailing {w}-day window. NaN if no events in the window."
        descriptions[f"log_energy_{w}d"] = f"log10(1 + sum of radiated seismic energy [Joules, via 10^(1.5*mag+4.8)] over the trailing {w}-day window)."
    for w in B_VALUE_WINDOWS:
        descriptions[f"b_value_{w}d"] = (f"Gutenberg-Richter b-value (Aki/Utsu MLE) over the trailing {w}-day window, using events >= mc_cell. "
                                          f"NaN if fewer than {MIN_EVENTS_FOR_B} qualifying events in the window (unreliable estimate).")
        descriptions[f"b_value_{w}d_n_events"] = f"Number of events >= mc_cell used in the {w}-day b-value estimate (reliability indicator for b_value_{w}d)."
    for hl in DECAY_HALF_LIVES_DAYS:
        descriptions[f"decay_count_hl{hl}d"] = (
            f"Exponentially recency-weighted running event count for this cell (half-life {hl} days: an "
            f"event this many days old retains half its weight, {2*hl} days old a quarter, decaying "
            f"forever rather than dropping to zero outside a fixed window). Prioritizes very recent "
            f"activity far more than the flat rolling_count windows above.")
        descriptions[f"decay_log_energy_hl{hl}d"] = (
            f"log10(1 + exponentially recency-weighted running radiated-energy sum, half-life {hl} days) - "
            f"same decay idea as decay_count_hl{hl}d applied to energy instead of raw counts.")
    for w in SIG_COUNT_WINDOWS:
        descriptions[f"sig_count_{w}d"] = f"Count of events with magnitude >= {args.mag_threshold} in this cell in the trailing {w}-day window."
    descriptions["days_since_last_sig"] = (f"Days since the last magnitude >= {args.mag_threshold} event in this cell "
                                           f"(NaN if none since the catalog start).")
    descriptions["sig_rate_hist"] = (f"Long-run rate of magnitude >= {args.mag_threshold} events per day in this cell, "
                                     f"from the catalog start through day t (expanding).")
    for h in HIT_RATE_HORIZONS:
        descriptions[f"cell_hit_rate_h{h}"] = (
            f"Cell prior: fraction of this cell's past days d that were followed by a magnitude >= "
            f"{args.mag_threshold} event within (d, d+{h}], over days whose window had closed by day t "
            f"(d + {h} <= t). The cell's own climatological answer to the horizon-{h} question.")
    descriptions["omori_rate_own"] = (
        f"Omori-Utsu aftershock-rate proxy at the end of day t: sum over this cell's events with M >= "
        f"{OMORI_M_REF} in the last {OMORI_KERNEL_DAYS} days of 10^({OMORI_ALPHA}(M-{OMORI_M_REF})) * "
        f"(days_elapsed + {OMORI_C})^-{OMORI_P}. Fixed generic constants (ETAS triggering term).")
    descriptions["omori_rate_nb"] = "Same as omori_rate_own, summed over the 8 neighbouring 1x1 degree cells."
    descriptions["mean_depth_365d"] = "Mean hypocentral depth (km) of this cell's events in the trailing 365 days."
    descriptions[f"neighbor_decay_count_hl{NEIGHBOR_DECAY_HALF_LIFE_DAYS}d"] = (
        f"Exponentially recency-weighted running event count (half-life {NEIGHBOR_DECAY_HALF_LIFE_DAYS} days), "
        f"summed over this cell's 8 surrounding 1x1 degree cells (Moore neighborhood) - NOT this cell's own "
        f"events. Captures geographic spillover (cluster/aftershock migration into neighboring territory) "
        f"that cell_lat/cell_lon alone, used only as a static coordinate, cannot represent.")

    dict_rows = []
    for col in ordered_cols:
        dict_rows.append({
            "column": col,
            "dtype": "datetime64[UTC]" if col == "day" else ("int8" if col in target_cols else "float32"),
            "pct_missing": round(100 * float(n_nan[col]) / n_rows, 3),
            "description": descriptions.get(col, ""),
        })
    dict_df = pd.DataFrame(dict_rows)
    dict_df.to_csv(dict_path, index=False)
    print(f"Data dictionary written to: {dict_path.resolve()}")

    report = {
        "grid_size_deg": GRID_SIZE_DEG,
        "min_events_per_cell": args.min_events_per_cell,
        "n_active_cells": int(n_active),
        "n_active_cells_by_static_end": n_static,
        "n_cells_joined_after_static_end": int(n_active - n_static),
        "n_total_cells_with_any_event": int(len(cell_counts)),
        "active_cell_event_coverage_pct": round(float(coverage_pct), 2),
        "warmup_min_events": WARMUP_MIN_EVENTS,
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "mag_threshold": args.mag_threshold,
        "min_events_for_b_value": MIN_EVENTS_FOR_B,
        "static_end": args.static_end,
        "origin_stride_days": args.origin_stride,
        "catalog_rows": int(len(df)),
        "catalog_date_range": [str(df["time"].min()), str(df["time"].max())],
        "active_cell_event_coverage_full_catalog_pct": round(float(coverage_full_pct), 2),
        "rows_dropped_warmup": int(dropped_warmup),
        "rows_dropped_no_label": int(dropped_no_label),
        "final_row_count": int(n_rows),
        "final_row_count_long": int(n_rows * len(forecast_data.HORIZONS)),
        "final_column_count": int(len(ordered_cols)),
        "target_positive_rate": round(float(pos_rate), 4),
        "target_positive_rate_by_horizon_day": {int(k): float(v) for k, v in pos_rate_by_horizon.items()},
        "target_positive_count": int(n_pos.sum()),
        "target_positive_count_by_horizon_day": {int(h): int(n_pos[f"target_h{h}"]) for h in forecast_data.HORIZONS},
        "date_range": [str(first_day), str(last_day)],
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Feature engineering report written to: {report_path.resolve()}")


if __name__ == "__main__":
    main()
