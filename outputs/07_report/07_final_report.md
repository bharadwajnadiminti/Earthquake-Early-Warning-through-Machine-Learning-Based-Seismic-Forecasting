# Automatic Earthquake Forecasting — Final Model Report

Pipeline: seismic data collection -> preprocessing -> feature extraction -> ML model training -> forecast output -> early warning alert.

## 1. Target Definition

**Formulation:** spatio-temporal binary classification. The study region is gridded into **1.0 deg x 1.0 deg** cells; only **active cells** (>= 50 catalog events) are modeled — **383** of 4689 cells with any recorded event, covering **89.95%** of all catalog events.

**Causal cell entry (no selection leakage):** 298 cells had >= 50 events by the end of the training period (2026-03-31) and are modeled from their warm-up onward; 85 more joined later, each only from the day its cumulative count reached 50. Each cell's completeness magnitude uses only events up to the training end (or its entry day). Earlier versions chose cells and Mc from the whole catalog, so test-period events influenced which cells were modeled.

**Multi-horizon target:** for every active cell *c*, day *t*, and horizon_day *h* in 1..7: **y=1** if at least one event with magnitude >= **4.5** occurs in cell *c* during **(t, t+h]** days (strictly after t — features use only information available through end of day t); **y=0** otherwise. Each (cell, day) row is expanded into 7 output rows (one per horizon_day), with `horizon_day` itself included as an ordinary input feature. This lets one trained model answer "risk by tomorrow" and "risk by day 7" as genuinely different questions — an earlier version of this project used a single fixed 7-day window only, which meant a day-by-day forecast dashboard could only ever show one repeated number. See §4b below for evidence this was fixed.

**Magnitude threshold justification:** M4.5 is the standard "moderately damaging / broadly felt" cutoff used in operational seismology and short-term forecasting studies. It was also chosen for statistical power: at this catalog's size and span, M4.5+ yields a workable ~4.86% positive rate at (cell, day) granularity for the full 7-day horizon, versus M5.0+ which would push the positive rate into the low single digits and leave too few positive examples per cross-validation fold.

**Warm-up:** a cell's rows only start once it has accumulated >= 5 historical events (insufficient history before that to compute meaningful rolling features).

- Final feature matrix: **192,736** (cell, origin day) rows x 7 horizons = **1,349,152** examples, **41,997** positive (3.11% averaged across all horizons).
- Date range: 2025-01-01 00:00:00+00:00 -> 2026-10-14 00:00:00+00:00
- Rows dropped in per-cell warm-up: 10,361
- (cell, day) rows dropped (no complete 7-day future window): 2,676
- **Positive rate by horizon_day** (rises with horizon_day - a longer window gives more chances for an event, and is the reason a single model trained on this can tell "risk by tomorrow" apart from "risk by day 7"): day 1: 1.09%, day 2: 1.89%, day 3: 2.59%, day 4: 3.22%, day 5: 3.80%, day 6: 4.34%, day 7: 4.86%

**Note on formulation:** this is one reasonable, standard choice — not the only one. A finer grid (0.1-0.5 deg) with a shorter horizon over a single well-studied region (e.g. California, Japan) would likely forecast better and be more directly comparable to published regional models; the global/1-degree/7-day choice here maximizes usable positive examples given the ~21-month catalog window available. See scripts/04_feature_engineering.py docstring for the full reasoning.

## 2. Features

50 columns total (including `day`, `cell_lat`, `cell_lon`, and `target`). Full data dictionary: `outputs/04_features/04_data_dictionary.csv`.

| Column | Type | % Missing | Description |
|---|---|---|---|
| `day` | datetime64[UTC] | 0.0% | Forecast origin date (UTC midnight). Features use data through end of this day; target looks forward. |
| `cell_lat` | float32 | 0.0% | Latitude of the 1.0 deg grid cell centroid. |
| `cell_lon` | float32 | 0.0% | Longitude of the 1.0 deg grid cell centroid. |
| `mc_cell` | float32 | 0.0% | Per-cell magnitude of completeness (MAXC + 0.2 correction), static, computed from full cell history. |
| `historical_event_count` | float32 | 0.0% | Cumulative count of catalog events in this cell from the start of the catalog through day t (cell 'maturity'). |
| `days_since_last_event` | float32 | 0.0% | Days since the most recent event in this cell, as of day t (inter-event-time proxy). |
| `rolling_count_7d` | float32 | 0.0% | Count of events in this cell in the trailing 7-day window ending on day t (inclusive) - seismicity rate. |
| `rolling_mean_mag_7d` | float32 | 26.652% | Mean magnitude of events in this cell in the trailing 7-day window. NaN if no events in the window. |
| `rolling_max_mag_7d` | float32 | 26.652% | Max magnitude of events in this cell in the trailing 7-day window. NaN if no events in the window. |
| `log_energy_7d` | float32 | 0.0% | log10(1 + sum of radiated seismic energy [Joules, via 10^(1.5*mag+4.8)] over the trailing 7-day window). |
| `rolling_count_30d` | float32 | 0.0% | Count of events in this cell in the trailing 30-day window ending on day t (inclusive) - seismicity rate. |
| `rolling_mean_mag_30d` | float32 | 6.355% | Mean magnitude of events in this cell in the trailing 30-day window. NaN if no events in the window. |
| `rolling_max_mag_30d` | float32 | 6.355% | Max magnitude of events in this cell in the trailing 30-day window. NaN if no events in the window. |
| `log_energy_30d` | float32 | 0.0% | log10(1 + sum of radiated seismic energy [Joules, via 10^(1.5*mag+4.8)] over the trailing 30-day window). |
| `rolling_count_90d` | float32 | 0.0% | Count of events in this cell in the trailing 90-day window ending on day t (inclusive) - seismicity rate. |
| `rolling_mean_mag_90d` | float32 | 1.505% | Mean magnitude of events in this cell in the trailing 90-day window. NaN if no events in the window. |
| `rolling_max_mag_90d` | float32 | 1.505% | Max magnitude of events in this cell in the trailing 90-day window. NaN if no events in the window. |
| `log_energy_90d` | float32 | 0.0% | log10(1 + sum of radiated seismic energy [Joules, via 10^(1.5*mag+4.8)] over the trailing 90-day window). |
| `rolling_count_365d` | float32 | 0.0% | Count of events in this cell in the trailing 365-day window ending on day t (inclusive) - seismicity rate. |
| `rolling_mean_mag_365d` | float32 | 0.05% | Mean magnitude of events in this cell in the trailing 365-day window. NaN if no events in the window. |
| `rolling_max_mag_365d` | float32 | 0.05% | Max magnitude of events in this cell in the trailing 365-day window. NaN if no events in the window. |
| `log_energy_365d` | float32 | 0.0% | log10(1 + sum of radiated seismic energy [Joules, via 10^(1.5*mag+4.8)] over the trailing 365-day window). |
| `decay_count_hl3d` | float32 | 0.0% | Exponentially recency-weighted running event count for this cell (half-life 3 days: an event this many days old retains half its weight, 6 days old a quarter, decaying forever rather than dropping to zero outside a fixed window). Prioritizes very recent activity far more than the flat rolling_count windows above. |
| `decay_log_energy_hl3d` | float32 | 0.0% | log10(1 + exponentially recency-weighted running radiated-energy sum, half-life 3 days) - same decay idea as decay_count_hl3d applied to energy instead of raw counts. |
| `decay_count_hl10d` | float32 | 0.0% | Exponentially recency-weighted running event count for this cell (half-life 10 days: an event this many days old retains half its weight, 20 days old a quarter, decaying forever rather than dropping to zero outside a fixed window). Prioritizes very recent activity far more than the flat rolling_count windows above. |
| `decay_log_energy_hl10d` | float32 | 0.0% | log10(1 + exponentially recency-weighted running radiated-energy sum, half-life 10 days) - same decay idea as decay_count_hl10d applied to energy instead of raw counts. |
| `neighbor_decay_count_hl3d` | float32 | 0.0% | Exponentially recency-weighted running event count (half-life 3 days), summed over this cell's 8 surrounding 1x1 degree cells (Moore neighborhood) - NOT this cell's own events. Captures geographic spillover (cluster/aftershock migration into neighboring territory) that cell_lat/cell_lon alone, used only as a static coordinate, cannot represent. |
| `b_value_90d` | float32 | 46.493% | Gutenberg-Richter b-value (Aki/Utsu MLE) over the trailing 90-day window, using events >= mc_cell. NaN if fewer than 10 qualifying events in the window (unreliable estimate). |
| `b_value_90d_n_events` | float32 | 0.0% | Number of events >= mc_cell used in the 90-day b-value estimate (reliability indicator for b_value_90d). |
| `b_value_365d` | float32 | 17.065% | Gutenberg-Richter b-value (Aki/Utsu MLE) over the trailing 365-day window, using events >= mc_cell. NaN if fewer than 10 qualifying events in the window (unreliable estimate). |
| `b_value_365d_n_events` | float32 | 0.0% | Number of events >= mc_cell used in the 365-day b-value estimate (reliability indicator for b_value_365d). |
| `sig_count_7d` | float32 | 0.0% | Count of events with magnitude >= 4.5 in this cell in the trailing 7-day window. |
| `sig_count_30d` | float32 | 0.0% | Count of events with magnitude >= 4.5 in this cell in the trailing 30-day window. |
| `sig_count_365d` | float32 | 0.0% | Count of events with magnitude >= 4.5 in this cell in the trailing 365-day window. |
| `days_since_last_sig` | float32 | 65.028% | Days since the last magnitude >= 4.5 event in this cell (NaN if none since the catalog start). |
| `sig_rate_hist` | float32 | 0.0% | Long-run rate of magnitude >= 4.5 events per day in this cell, from the catalog start through day t (expanding). |
| `cell_hit_rate_h1` | float32 | 0.01% | Cell prior: fraction of this cell's past days d that were followed by a magnitude >= 4.5 event within (d, d+1], over days whose window had closed by day t (d + 1 <= t). The cell's own climatological answer to the horizon-1 question. |
| `cell_hit_rate_h7` | float32 | 0.229% | Cell prior: fraction of this cell's past days d that were followed by a magnitude >= 4.5 event within (d, d+7], over days whose window had closed by day t (d + 7 <= t). The cell's own climatological answer to the horizon-7 question. |
| `omori_rate_own` | float32 | 0.0% | Omori-Utsu aftershock-rate proxy at the end of day t: sum over this cell's events with M >= 4.0 in the last 365 days of 10^(1.0(M-4.0)) * (days_elapsed + 0.05)^-1.1. Fixed generic constants (ETAS triggering term). |
| `omori_rate_nb` | float32 | 0.0% | Same as omori_rate_own, summed over the 8 neighbouring 1x1 degree cells. |
| `mean_depth_365d` | float32 | 0.05% | Mean hypocentral depth (km) of this cell's events in the trailing 365 days. |
| `doy_sin` | float32 | 0.0% | sin(2*pi*day_of_year/365.25) - cyclical seasonal encoding. |
| `doy_cos` | float32 | 0.0% | cos(2*pi*day_of_year/365.25) - cyclical seasonal encoding. |
| `target_h1` | int8 | 0.0% | 1 if >=1 event with magnitude >= 4.5 occurs in this cell during (day t, day t+1]; else 0. Stages 05/06 expand these into (features, horizon_day=1) -> label examples. |
| `target_h2` | int8 | 0.0% | 1 if >=1 event with magnitude >= 4.5 occurs in this cell during (day t, day t+2]; else 0. Stages 05/06 expand these into (features, horizon_day=2) -> label examples. |
| `target_h3` | int8 | 0.0% | 1 if >=1 event with magnitude >= 4.5 occurs in this cell during (day t, day t+3]; else 0. Stages 05/06 expand these into (features, horizon_day=3) -> label examples. |
| `target_h4` | int8 | 0.0% | 1 if >=1 event with magnitude >= 4.5 occurs in this cell during (day t, day t+4]; else 0. Stages 05/06 expand these into (features, horizon_day=4) -> label examples. |
| `target_h5` | int8 | 0.0% | 1 if >=1 event with magnitude >= 4.5 occurs in this cell during (day t, day t+5]; else 0. Stages 05/06 expand these into (features, horizon_day=5) -> label examples. |
| `target_h6` | int8 | 0.0% | 1 if >=1 event with magnitude >= 4.5 occurs in this cell during (day t, day t+6]; else 0. Stages 05/06 expand these into (features, horizon_day=6) -> label examples. |
| `target_h7` | int8 | 0.0% | 1 if >=1 event with magnitude >= 4.5 occurs in this cell during (day t, day t+7]; else 0. Stages 05/06 expand these into (features, horizon_day=7) -> label examples. |

## 3. Chronological Split

Fixed-date chronological split (`scripts/common.py`; ~70/15/15 of the days), with a 7-day purge gap at each boundary (the label looks up to 7 days into the future, so rows near a split boundary would otherwise leak information across it). Rows are (cell, origin day); each is scored at all 7 horizons.

| Split | Rows | Date range | Positive rate |
|---|---|---|---|
| Train | 123,143 | 2025-01-01 00:00:00+00:00 -> 2026-03-24 00:00:00+00:00 | 3.04% |
| Val | 31,794 | 2026-04-01 00:00:00+00:00 -> 2026-07-08 00:00:00+00:00 | 3.18% |
| Test | 33,294 | 2026-07-16 00:00:00+00:00 -> 2026-10-14 00:00:00+00:00 | 3.31% |

## 4. Model Comparison (Test Set)

| model                    | family        | horizon_kind    |   val_log_loss |   roc_auc |   pr_auc |   precision@0.5 |   recall@0.5 |   f1@0.5 |   f1@best_thresh |   brier_score |   log_loss |
|:-------------------------|:--------------|:----------------|---------------:|----------:|---------:|----------------:|-------------:|---------:|-----------------:|--------------:|-----------:|
| Neural net: GRU          | neural_net    | multihorizon_nn |      0.0994066 |  0.923144 | 0.352563 |        0.745384 |    0.099391  | 0.175394 |         0.359906 |     0.0257183 |  0.0943397 |
| Neural net: LSTM         | neural_net    | multihorizon_nn |      0.0996354 |  0.922877 | 0.349268 |        0.751285 |    0.0947259 | 0.168239 |         0.356667 |     0.0257783 |  0.0944725 |
| XGBoost                  | boosted_trees | hazard          |      0.101589  |  0.922846 | 0.343232 |        0.658575 |    0.10898   | 0.187014 |         0.360096 |     0.0258577 |  0.0949008 |
| Neural net: MLP          | neural_net    | multihorizon_nn |      0.0997424 |  0.92156  | 0.347908 |        0.748441 |    0.0933005 | 0.165918 |         0.357893 |     0.0258246 |  0.094886  |
| Neural net: 1D-CNN       | neural_net    | multihorizon_nn |      0.099752  |  0.921555 | 0.344308 |        0.709372 |    0.106907  | 0.185811 |         0.354451 |     0.0258791 |  0.0950247 |
| Neural net: Bi-LSTM      | neural_net    | multihorizon_nn |      0.0994476 |  0.921065 | 0.351174 |        0.732935 |    0.111313  | 0.193273 |         0.351887 |     0.0257444 |  0.094802  |
| LightGBM                 | boosted_trees | cumulative      |      0.101115  |  0.920495 | 0.349496 |        0.8096   |    0.0655695 | 0.121314 |         0.350457 |     0.0259913 |  0.0953574 |
| AdaBoost + Decision Tree | adaboost      | cumulative      |      0.106151  |  0.906719 | 0.236414 |        0.500674 |    0.144486  | 0.224256 |         0.302819 |     0.0270842 |  0.100225  |
| AdaBoost + Random Forest | adaboost      | cumulative      |      0.107574  |  0.904592 | 0.262585 |        0        |    0         | 0        |         0.310503 |     0.0274334 |  0.102213  |

Cross-validation inside the train split: model search: fit on the first 75% of train days, scored on the purged last 25% (scripts/model_search.py) (see `scripts/05_train_models.py`).

**Neural net: MLP — best hyperparameters:**
```json
{
  "horizon_kind": "multihorizon_nn",
  "family": "neural_net",
  "validation_log_loss": 0.09974244390888616,
  "architecture": "mlp",
  "epochs_trained": 6
}
```

**Neural net: 1D-CNN — best hyperparameters:**
```json
{
  "horizon_kind": "multihorizon_nn",
  "family": "neural_net",
  "validation_log_loss": 0.09975203249350527,
  "architecture": "cnn",
  "epochs_trained": 6
}
```

**Neural net: GRU — best hyperparameters:**
```json
{
  "horizon_kind": "multihorizon_nn",
  "family": "neural_net",
  "validation_log_loss": 0.09940656400976589,
  "architecture": "gru",
  "epochs_trained": 6
}
```

**Neural net: LSTM — best hyperparameters:**
```json
{
  "horizon_kind": "multihorizon_nn",
  "family": "neural_net",
  "validation_log_loss": 0.09963536139714325,
  "architecture": "lstm",
  "epochs_trained": 6
}
```

**Neural net: Bi-LSTM — best hyperparameters:**
```json
{
  "horizon_kind": "multihorizon_nn",
  "family": "neural_net",
  "validation_log_loss": 0.09944761089267479,
  "architecture": "bilstm",
  "epochs_trained": 6
}
```

**XGBoost — best hyperparameters:**
```json
{
  "horizon_kind": "hazard",
  "family": "boosted_trees",
  "validation_log_loss": 0.10158884804401651,
  "library": "xgboost",
  "kind": "hazard",
  "params": {
    "max_depth": 2,
    "learning_rate": 0.10127643096968685,
    "min_child_weight": 21.312140994390617,
    "subsample": 0.7625547445760282,
    "colsample_bytree": 0.9070101923330174,
    "reg_lambda": 0.24212393072538826,
    "gamma": 0.5,
    "scale_pos_weight": 1.0
  },
  "n_estimators_used": 76,
  "search_holdout_log_loss": 0.07792065042608018,
  "search_holdout_pr_auc": 0.3462719755249348
}
```

**LightGBM — best hyperparameters:**
```json
{
  "horizon_kind": "cumulative",
  "family": "boosted_trees",
  "validation_log_loss": 0.10111524689832119,
  "library": "lightgbm",
  "kind": "cumulative",
  "params": {
    "num_leaves": 7,
    "learning_rate": 0.06861803828810649,
    "min_child_samples": 769,
    "subsample": 0.9217443662451883,
    "subsample_freq": 1,
    "colsample_bytree": 0.7336908007776457,
    "reg_lambda": 6.38198726557194,
    "min_split_gain": 0.1,
    "scale_pos_weight": 31.858161164900512
  },
  "n_estimators_used": 110,
  "search_holdout_log_loss": 0.07902907979140532,
  "search_holdout_pr_auc": 0.32996783474173036
}
```

**AdaBoost + Decision Tree — best hyperparameters:**
```json
{
  "horizon_kind": "cumulative",
  "family": "adaboost",
  "validation_log_loss": 0.10615062481304208,
  "params": {
    "estimator__max_depth": 5,
    "n_estimators": 200,
    "learning_rate": 0.6,
    "class_weight": "balanced"
  },
  "sample_frac": 0.25,
  "fit_examples": 215644,
  "params_source": "earlier full GridSearchCV over the proposal's grid (commit f238509)"
}
```

**AdaBoost + Random Forest — best hyperparameters:**
```json
{
  "horizon_kind": "cumulative",
  "family": "adaboost",
  "validation_log_loss": 0.10757359123773451,
  "params": {
    "n_estimators": 200,
    "estimator__max_features": "sqrt",
    "inner_rf": "15 trees, max_depth 4",
    "class_weight": "balanced"
  },
  "sample_frac": 0.25,
  "fit_examples": 215644,
  "params_source": "earlier full GridSearchCV over the proposal's grid (commit f238509)"
}
```

## 4b. Risk by Forecast Horizon (Test Set)

Direct evidence that the multi-horizon target (Section 1) actually gives day-by-day variation instead of one repeated number: mean predicted P(event by horizon_day) for each model, split out by horizon_day. It should climb monotonically with horizon_day (a longer window gives more chances for an event) and differ visibly between horizon_day=1 and horizon_day=7 — the two things a single-fixed-window model could never do.

| model                                 |   horizon_day |     n |   positive_rate |   mean_predicted_proba |   roc_auc |   pr_auc |   brier |   log_loss |
|:--------------------------------------|--------------:|------:|----------------:|-----------------------:|----------:|---------:|--------:|-----------:|
| Neural net: MLP                       |             1 | 33294 |          0.011  |                 0.0129 |    0.9212 |   0.2495 |  0.0094 |     0.0416 |
| Neural net: MLP                       |             2 | 33294 |          0.0196 |                 0.0172 |    0.9151 |   0.2753 |  0.0163 |     0.0662 |
| Neural net: MLP                       |             3 | 33294 |          0.0272 |                 0.0305 |    0.9155 |   0.3046 |  0.022  |     0.0844 |
| Neural net: MLP                       |             4 | 33294 |          0.0342 |                 0.0322 |    0.9146 |   0.332  |  0.0272 |     0.0998 |
| Neural net: MLP                       |             5 | 33294 |          0.0406 |                 0.0447 |    0.9146 |   0.3542 |  0.0314 |     0.1129 |
| Neural net: MLP                       |             6 | 33294 |          0.0467 |                 0.0516 |    0.9143 |   0.3733 |  0.0354 |     0.1246 |
| Neural net: MLP                       |             7 | 33294 |          0.0525 |                 0.0599 |    0.9138 |   0.393  |  0.039  |     0.1348 |
| Neural net: 1D-CNN                    |             1 | 33294 |          0.011  |                 0.0156 |    0.9225 |   0.2455 |  0.0095 |     0.0424 |
| Neural net: 1D-CNN                    |             2 | 33294 |          0.0196 |                 0.0163 |    0.9175 |   0.2743 |  0.0164 |     0.0661 |
| Neural net: 1D-CNN                    |             3 | 33294 |          0.0272 |                 0.0264 |    0.9154 |   0.3015 |  0.0221 |     0.0844 |
| Neural net: 1D-CNN                    |             4 | 33294 |          0.0342 |                 0.0368 |    0.915  |   0.3308 |  0.027  |     0.0994 |
| Neural net: 1D-CNN                    |             5 | 33294 |          0.0406 |                 0.0459 |    0.9133 |   0.3472 |  0.0316 |     0.1132 |
| Neural net: 1D-CNN                    |             6 | 33294 |          0.0467 |                 0.0497 |    0.9128 |   0.3646 |  0.0355 |     0.1247 |
| Neural net: 1D-CNN                    |             7 | 33294 |          0.0525 |                 0.0551 |    0.9126 |   0.3837 |  0.0391 |     0.1349 |
| Neural net: GRU                       |             1 | 33294 |          0.011  |                 0.0127 |    0.9217 |   0.2513 |  0.0094 |     0.0417 |
| Neural net: GRU                       |             2 | 33294 |          0.0196 |                 0.0178 |    0.9176 |   0.2802 |  0.0163 |     0.0657 |
| Neural net: GRU                       |             3 | 33294 |          0.0272 |                 0.0301 |    0.9166 |   0.3099 |  0.0219 |     0.0839 |
| Neural net: GRU                       |             4 | 33294 |          0.0342 |                 0.0341 |    0.916  |   0.3375 |  0.027  |     0.0991 |
| Neural net: GRU                       |             5 | 33294 |          0.0406 |                 0.0424 |    0.9162 |   0.3609 |  0.0312 |     0.1117 |
| Neural net: GRU                       |             6 | 33294 |          0.0467 |                 0.0548 |    0.9149 |   0.3755 |  0.0354 |     0.1242 |
| Neural net: GRU                       |             7 | 33294 |          0.0525 |                 0.0594 |    0.9149 |   0.3947 |  0.0388 |     0.1341 |
| Neural net: LSTM                      |             1 | 33294 |          0.011  |                 0.0124 |    0.9225 |   0.2478 |  0.0094 |     0.0416 |
| Neural net: LSTM                      |             2 | 33294 |          0.0196 |                 0.0176 |    0.9181 |   0.2766 |  0.0164 |     0.0659 |
| Neural net: LSTM                      |             3 | 33294 |          0.0272 |                 0.0304 |    0.9166 |   0.3077 |  0.0219 |     0.0839 |
| Neural net: LSTM                      |             4 | 33294 |          0.0342 |                 0.0348 |    0.916  |   0.3358 |  0.027  |     0.0991 |
| Neural net: LSTM                      |             5 | 33294 |          0.0406 |                 0.0411 |    0.9155 |   0.3559 |  0.0314 |     0.1121 |
| Neural net: LSTM                      |             6 | 33294 |          0.0467 |                 0.0549 |    0.9144 |   0.3725 |  0.0354 |     0.1244 |
| Neural net: LSTM                      |             7 | 33294 |          0.0525 |                 0.0601 |    0.9144 |   0.3923 |  0.0389 |     0.1343 |
| Neural net: Bi-LSTM                   |             1 | 33294 |          0.011  |                 0.0109 |    0.9189 |   0.2537 |  0.0093 |     0.0415 |
| Neural net: Bi-LSTM                   |             2 | 33294 |          0.0196 |                 0.0188 |    0.9164 |   0.2827 |  0.0162 |     0.0655 |
| Neural net: Bi-LSTM                   |             3 | 33294 |          0.0272 |                 0.0329 |    0.9137 |   0.309  |  0.022  |     0.0847 |
| Neural net: Bi-LSTM                   |             4 | 33294 |          0.0342 |                 0.0421 |    0.9131 |   0.3362 |  0.027  |     0.1003 |
| Neural net: Bi-LSTM                   |             5 | 33294 |          0.0406 |                 0.0436 |    0.9123 |   0.3534 |  0.0314 |     0.1128 |
| Neural net: Bi-LSTM                   |             6 | 33294 |          0.0467 |                 0.0459 |    0.912  |   0.3715 |  0.0354 |     0.1244 |
| Neural net: Bi-LSTM                   |             7 | 33294 |          0.0525 |                 0.058  |    0.9122 |   0.3937 |  0.0388 |     0.1345 |
| XGBoost                               |             1 | 33294 |          0.011  |                 0.0114 |    0.9209 |   0.2298 |  0.0095 |     0.0421 |
| XGBoost                               |             2 | 33294 |          0.0196 |                 0.0201 |    0.9167 |   0.2629 |  0.0164 |     0.0661 |
| XGBoost                               |             3 | 33294 |          0.0272 |                 0.0279 |    0.9149 |   0.2936 |  0.0221 |     0.0846 |
| XGBoost                               |             4 | 33294 |          0.0342 |                 0.0351 |    0.9144 |   0.3244 |  0.0271 |     0.0998 |
| XGBoost                               |             5 | 33294 |          0.0406 |                 0.0418 |    0.9137 |   0.3454 |  0.0315 |     0.113  |
| XGBoost                               |             6 | 33294 |          0.0467 |                 0.0481 |    0.9135 |   0.3662 |  0.0355 |     0.1244 |
| XGBoost                               |             7 | 33294 |          0.0525 |                 0.0542 |    0.9137 |   0.3885 |  0.0389 |     0.1344 |
| LightGBM                              |             1 | 33294 |          0.011  |                 0.0113 |    0.9199 |   0.249  |  0.0095 |     0.0417 |
| LightGBM                              |             2 | 33294 |          0.0196 |                 0.0184 |    0.9136 |   0.2814 |  0.0163 |     0.0659 |
| LightGBM                              |             3 | 33294 |          0.0272 |                 0.0259 |    0.91   |   0.3059 |  0.0222 |     0.085  |
| LightGBM                              |             4 | 33294 |          0.0342 |                 0.0334 |    0.9082 |   0.329  |  0.0273 |     0.1007 |
| LightGBM                              |             5 | 33294 |          0.0406 |                 0.0404 |    0.908  |   0.348  |  0.0318 |     0.114  |
| LightGBM                              |             6 | 33294 |          0.0467 |                 0.0482 |    0.9087 |   0.3676 |  0.0357 |     0.1253 |
| LightGBM                              |             7 | 33294 |          0.0525 |                 0.0538 |    0.9097 |   0.3919 |  0.0391 |     0.135  |
| AdaBoost + Decision Tree              |             1 | 33294 |          0.011  |                 0.0146 |    0.8995 |   0.1602 |  0.0097 |     0.044  |
| AdaBoost + Decision Tree              |             2 | 33294 |          0.0196 |                 0.0254 |    0.9004 |   0.1709 |  0.0172 |     0.0706 |
| AdaBoost + Decision Tree              |             3 | 33294 |          0.0272 |                 0.0345 |    0.9014 |   0.1906 |  0.0231 |     0.0886 |
| AdaBoost + Decision Tree              |             4 | 33294 |          0.0342 |                 0.0358 |    0.8975 |   0.2171 |  0.0282 |     0.1045 |
| AdaBoost + Decision Tree              |             5 | 33294 |          0.0406 |                 0.0378 |    0.8938 |   0.2342 |  0.033  |     0.1188 |
| AdaBoost + Decision Tree              |             6 | 33294 |          0.0467 |                 0.045  |    0.8907 |   0.2496 |  0.0372 |     0.1319 |
| AdaBoost + Decision Tree              |             7 | 33294 |          0.0525 |                 0.045  |    0.8906 |   0.2719 |  0.0412 |     0.1432 |
| AdaBoost + Random Forest              |             1 | 33294 |          0.011  |                 0.0132 |    0.8958 |   0.151  |  0.0099 |     0.0449 |
| AdaBoost + Random Forest              |             2 | 33294 |          0.0196 |                 0.0198 |    0.8931 |   0.1878 |  0.017  |     0.0702 |
| AdaBoost + Random Forest              |             3 | 33294 |          0.0272 |                 0.0253 |    0.8909 |   0.207  |  0.0231 |     0.0901 |
| AdaBoost + Random Forest              |             4 | 33294 |          0.0342 |                 0.0299 |    0.8909 |   0.2265 |  0.0287 |     0.1075 |
| AdaBoost + Random Forest              |             5 | 33294 |          0.0406 |                 0.0333 |    0.8893 |   0.2462 |  0.0337 |     0.1232 |
| AdaBoost + Random Forest              |             6 | 33294 |          0.0467 |                 0.0504 |    0.8876 |   0.2539 |  0.0379 |     0.1342 |
| AdaBoost + Random Forest              |             7 | 33294 |          0.0525 |                 0.0523 |    0.8872 |   0.2726 |  0.0417 |     0.1454 |
| Baseline: cell base rate              |             1 | 33294 |          0.011  |                 0.0134 |    0.7862 |   0.0324 |  0.0113 |     0.0574 |
| Baseline: cell base rate              |             2 | 33294 |          0.0196 |                 0.0228 |    0.8086 |   0.0614 |  0.0199 |     0.0886 |
| Baseline: cell base rate              |             3 | 33294 |          0.0272 |                 0.0307 |    0.8125 |   0.089  |  0.0271 |     0.1125 |
| Baseline: cell base rate              |             4 | 33294 |          0.0342 |                 0.0375 |    0.8177 |   0.1142 |  0.0334 |     0.1321 |
| Baseline: cell base rate              |             5 | 33294 |          0.0406 |                 0.0436 |    0.8209 |   0.1382 |  0.0389 |     0.1487 |
| Baseline: cell base rate              |             6 | 33294 |          0.0467 |                 0.0492 |    0.8222 |   0.1615 |  0.0437 |     0.1626 |
| Baseline: cell base rate              |             7 | 33294 |          0.0525 |                 0.0543 |    0.8243 |   0.1839 |  0.0481 |     0.175  |
| Baseline: recent-activity persistence |             1 | 33294 |          0.011  |                 0.0135 |    0.8899 |   0.0696 |  0.0104 |     0.0469 |
| Baseline: recent-activity persistence |             2 | 33294 |          0.0196 |                 0.0233 |    0.8829 |   0.1089 |  0.0179 |     0.0736 |
| Baseline: recent-activity persistence |             3 | 33294 |          0.0272 |                 0.0321 |    0.8791 |   0.1392 |  0.0243 |     0.0944 |
| Baseline: recent-activity persistence |             4 | 33294 |          0.0342 |                 0.0398 |    0.8774 |   0.1672 |  0.0298 |     0.1116 |
| Baseline: recent-activity persistence |             5 | 33294 |          0.0406 |                 0.0467 |    0.8756 |   0.1904 |  0.0346 |     0.1263 |
| Baseline: recent-activity persistence |             6 | 33294 |          0.0467 |                 0.0534 |    0.8744 |   0.2114 |  0.039  |     0.1394 |
| Baseline: recent-activity persistence |             7 | 33294 |          0.0525 |                 0.0593 |    0.8733 |   0.2302 |  0.0429 |     0.1511 |
| Baseline: ETAS (Omori-Utsu)           |             1 | 33294 |          0.011  |                 0.0111 |    0.9137 |   0.2481 |  0.0094 |     0.0421 |
| Baseline: ETAS (Omori-Utsu)           |             2 | 33294 |          0.0196 |                 0.0192 |    0.9087 |   0.2761 |  0.0163 |     0.0667 |
| Baseline: ETAS (Omori-Utsu)           |             3 | 33294 |          0.0272 |                 0.0262 |    0.9064 |   0.3016 |  0.0222 |     0.0858 |
| Baseline: ETAS (Omori-Utsu)           |             4 | 33294 |          0.0342 |                 0.0325 |    0.9055 |   0.3259 |  0.0273 |     0.1017 |
| Baseline: ETAS (Omori-Utsu)           |             5 | 33294 |          0.0406 |                 0.0382 |    0.9041 |   0.3429 |  0.0319 |     0.1156 |
| Baseline: ETAS (Omori-Utsu)           |             6 | 33294 |          0.0467 |                 0.0435 |    0.9032 |   0.3606 |  0.036  |     0.1279 |
| Baseline: ETAS (Omori-Utsu)           |             7 | 33294 |          0.0525 |                 0.0485 |    0.9026 |   0.378  |  0.0398 |     0.1388 |

Plot: `outputs/06_metrics/06_risk_by_horizon.png`.

## 4c. Skill Relative to Baselines (Test Set)

ROC-AUC alone overstates forecasting skill here: knowing which cells are seismically active already ranks rows well. The same test rows are therefore scored for three reference forecasts, all fit on the train split only (`scripts/baselines.py`): the cell's historical base rate, recent-activity persistence (how recently the cell had an M4.5+ event), and a simplified ETAS / Omori-Utsu model - the standard reference model in short-term earthquake forecasting.

| forecast                              |   roc_auc |   pr_auc |   brier |   log_loss |   mean_predicted |
|:--------------------------------------|----------:|---------:|--------:|-----------:|-----------------:|
| Baseline: cell base rate              |    0.8372 |   0.1351 |  0.0318 |     0.1253 |           0.0359 |
| Baseline: recent-activity persistence |    0.8924 |   0.206  |  0.0284 |     0.1062 |           0.0383 |
| Baseline: ETAS (Omori-Utsu)           |    0.9143 |   0.3388 |  0.0261 |     0.0969 |           0.0313 |
| Neural net: MLP                       |    0.9216 |   0.3479 |  0.0258 |     0.0949 |         nan      |
| Neural net: 1D-CNN                    |    0.9216 |   0.3443 |  0.0259 |     0.095  |         nan      |
| Neural net: GRU                       |    0.9231 |   0.3526 |  0.0257 |     0.0943 |         nan      |
| Neural net: LSTM                      |    0.9229 |   0.3493 |  0.0258 |     0.0945 |         nan      |
| Neural net: Bi-LSTM                   |    0.9211 |   0.3512 |  0.0257 |     0.0948 |         nan      |
| XGBoost                               |    0.9228 |   0.3432 |  0.0259 |     0.0949 |         nan      |
| LightGBM                              |    0.9205 |   0.3495 |  0.026  |     0.0954 |         nan      |
| AdaBoost + Decision Tree              |    0.9067 |   0.2364 |  0.0271 |     0.1002 |         nan      |
| AdaBoost + Random Forest              |    0.9046 |   0.2626 |  0.0274 |     0.1022 |         nan      |

ETAS baseline fitted parameters: alpha=0.1, p=1.3, c_days=0.05, beta=0.1378, K=0.04671, neighbor_weight=0.07293, m_trig=4, train_nll=0.07578, fit_rows=344799

Skill of each model relative to each reference: Brier skill score (BSS = 1 - Brier/Brier_ref, >0 is better than the reference), information gain (difference in mean log-likelihood, nats per row and per positive event, >0 is better), and PR-AUC lift (ratio).

| model                    | reference                             |   brier_skill_score |   info_gain_per_row |   info_gain_per_event |   pr_auc_lift |   roc_auc_delta |
|:-------------------------|:--------------------------------------|--------------------:|--------------------:|----------------------:|--------------:|----------------:|
| Neural net: MLP          | Baseline: cell base rate              |              0.1869 |              0.0304 |                0.9175 |        2.5743 |          0.0844 |
| Neural net: MLP          | Baseline: recent-activity persistence |              0.0909 |              0.0113 |                0.341  |        1.6887 |          0.0291 |
| Neural net: MLP          | Baseline: ETAS (Omori-Utsu)           |              0.011  |              0.0021 |                0.0622 |        1.0267 |          0.0073 |
| Neural net: 1D-CNN       | Baseline: cell base rate              |              0.1852 |              0.0302 |                0.9134 |        2.5477 |          0.0844 |
| Neural net: 1D-CNN       | Baseline: recent-activity persistence |              0.089  |              0.0112 |                0.3368 |        1.6712 |          0.0291 |
| Neural net: 1D-CNN       | Baseline: ETAS (Omori-Utsu)           |              0.0089 |              0.0019 |                0.058  |        1.0161 |          0.0073 |
| Neural net: GRU          | Baseline: cell base rate              |              0.1903 |              0.0309 |                0.934  |        2.6088 |          0.086  |
| Neural net: GRU          | Baseline: recent-activity persistence |              0.0946 |              0.0118 |                0.3575 |        1.7113 |          0.0307 |
| Neural net: GRU          | Baseline: ETAS (Omori-Utsu)           |              0.0151 |              0.0026 |                0.0787 |        1.0405 |          0.0089 |
| Neural net: LSTM         | Baseline: cell base rate              |              0.1884 |              0.0308 |                0.93   |        2.5844 |          0.0857 |
| Neural net: LSTM         | Baseline: recent-activity persistence |              0.0925 |              0.0117 |                0.3535 |        1.6953 |          0.0305 |
| Neural net: LSTM         | Baseline: ETAS (Omori-Utsu)           |              0.0128 |              0.0025 |                0.0747 |        1.0308 |          0.0086 |
| Neural net: Bi-LSTM      | Baseline: cell base rate              |              0.1895 |              0.0305 |                0.9201 |        2.5985 |          0.0839 |
| Neural net: Bi-LSTM      | Baseline: recent-activity persistence |              0.0937 |              0.0114 |                0.3435 |        1.7046 |          0.0286 |
| Neural net: Bi-LSTM      | Baseline: ETAS (Omori-Utsu)           |              0.0141 |              0.0021 |                0.0647 |        1.0364 |          0.0068 |
| XGBoost                  | Baseline: cell base rate              |              0.1859 |              0.0304 |                0.9171 |        2.5397 |          0.0857 |
| XGBoost                  | Baseline: recent-activity persistence |              0.0897 |              0.0113 |                0.3405 |        1.666  |          0.0304 |
| XGBoost                  | Baseline: ETAS (Omori-Utsu)           |              0.0098 |              0.002  |                0.0618 |        1.0129 |          0.0086 |
| LightGBM                 | Baseline: cell base rate              |              0.1817 |              0.0299 |                0.9033 |        2.5861 |          0.0833 |
| LightGBM                 | Baseline: recent-activity persistence |              0.085  |              0.0108 |                0.3267 |        1.6964 |          0.0281 |
| LightGBM                 | Baseline: ETAS (Omori-Utsu)           |              0.0047 |              0.0016 |                0.048  |        1.0314 |          0.0062 |
| AdaBoost + Decision Tree | Baseline: cell base rate              |              0.1473 |              0.025  |                0.7563 |        1.7493 |          0.0695 |
| AdaBoost + Decision Tree | Baseline: recent-activity persistence |              0.0466 |              0.006  |                0.1797 |        1.1475 |          0.0143 |
| AdaBoost + Decision Tree | Baseline: ETAS (Omori-Utsu)           |             -0.0372 |             -0.0033 |               -0.099  |        0.6977 |         -0.0076 |
| AdaBoost + Random Forest | Baseline: cell base rate              |              0.1363 |              0.0231 |                0.6963 |        1.943  |          0.0674 |
| AdaBoost + Random Forest | Baseline: recent-activity persistence |              0.0343 |              0.004  |                0.1197 |        1.2746 |          0.0122 |
| AdaBoost + Random Forest | Baseline: ETAS (Omori-Utsu)           |             -0.0506 |             -0.0053 |               -0.1591 |        0.7749 |         -0.0097 |

## 5. Best Model

**Neural net: GRU**

Neural net: GRU selected as best model: lowest calibrated log-loss on the validation hold-out (0.09941). Log-loss is a proper scoring rule, so it rewards probabilities that are both well ranked and well calibrated - what the dashboard shows. The choice is made on validation data only; on the test split it scored ROC-AUC 0.9231, PR-AUC 0.3526, log-loss 0.09434. Runner-up: Neural net: Bi-LSTM (validation log-loss 0.09945).

| Metric | Value |
|---|---|
| ROC-AUC | 0.9231 |
| PR-AUC (Average Precision) | 0.3526 |
| Precision @ 0.5 | 0.7454 |
| Recall @ 0.5 | 0.0994 |
| F1 @ 0.5 | 0.1754 |
| Best F1 threshold | 0.1775 |
| F1 @ best threshold | 0.3599 |
| Brier score (calibration) | 0.0257 |
| Log-loss | 0.0943 |
| Confusion matrix @ 0.5 [[TN,FP],[FN,TP]] | [[225079, 262], [6950, 767]] |

Plots: `outputs/06_metrics/06_roc_curves.png`, `06_pr_curves.png`, `06_confusion_matrices.png`, `06_calibration_curves.png`, `06_feature_importance_<model>.png`.

## 6. Forecast Dashboard (Web App)

`08_webapp/` implements the proposal's last two pipeline steps - **forecast output -> early warning alert** - as a local interactive dashboard: a live risk map with a "days ahead" slider (1-7) that now shows a genuinely different, model-predicted probability at each position (see Section 4b - this required the multi-horizon target change in Section 1; an earlier version showed one repeated number at every slider position), plus a per-cell Gutenberg-Richter magnitude readout (most-likely / severe-scenario, not a single deterministic value). It reuses `scripts/04_feature_engineering.py`'s own functions to compute each active cell's current feature row (the one row the training matrix above deliberately omits, since its label isn't knowable yet), so it can never compute a feature differently than the models were trained on. Run with `py -3.14 app.py` from `08_webapp/` -> http://127.0.0.1:5000 (the map needs a Google Maps API key in `08_webapp/.google_maps_key`). See `08_webapp/README.md` for the full feature list.

## 7. Reproducing This Report

```
cd scripts
py -3.14 01_fetch_and_update_data.py
py -3.14 03_preprocess.py
py -3.14 04_feature_engineering.py
py -3.14 05_train_models.py
py -3.14 06_evaluate_models.py
py -3.14 07_generate_report.py
py -3.14 09_backtest.py
cd ../08_webapp && py -3.14 app.py  # forecast dashboard
```

See the top-level `README.md` for the full pipeline description.
