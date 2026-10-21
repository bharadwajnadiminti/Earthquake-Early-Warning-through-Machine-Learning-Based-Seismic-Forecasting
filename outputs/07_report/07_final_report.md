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

40 columns total (including `day`, `cell_lat`, `cell_lon`, and `target`). Full data dictionary: `outputs/04_features/04_data_dictionary.csv`.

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

| model   |   roc_auc |   pr_auc |   precision@0.5 |   recall@0.5 |   f1@0.5 |   f1@best_thresh |   brier_score |   log_loss |
|:--------|----------:|---------:|----------------:|-------------:|---------:|-----------------:|--------------:|-----------:|
| XGBoost |  0.920611 | 0.334005 |               0 |            0 |        0 |         0.349636 |     0.0266847 |  0.0969842 |

Cross-validation inside the train split: 5 purged expanding-window day folds (see `scripts/05_train_models.py`).

**XGBoost — best hyperparameters:**
```json
{
  "best_params": {
    "n_estimators": 2000,
    "max_depth": 4,
    "learning_rate": 0.03
  },
  "best_iteration": 51,
  "fixed_params": {
    "objective": "binary:logistic",
    "booster": "gbtree",
    "eval_metric": "auc",
    "tree_method": "hist",
    "early_stopping_rounds": 50,
    "random_state": 42,
    "scale_pos_weight": 31.85816192626953,
    "n_jobs": -1
  },
  "scale_pos_weight": 31.85816192626953,
  "search": "fixed (--xgb-params)"
}
```

## 4b. Risk by Forecast Horizon (Test Set)

Direct evidence that the multi-horizon target (Section 1) actually gives day-by-day variation instead of one repeated number: mean predicted P(event by horizon_day) for each model, split out by horizon_day. It should climb monotonically with horizon_day (a longer window gives more chances for an event) and differ visibly between horizon_day=1 and horizon_day=7 — the two things a single-fixed-window model could never do.

| model                                 |   horizon_day |     n |   positive_rate |   mean_predicted_proba |   roc_auc |   pr_auc |   brier |   log_loss |
|:--------------------------------------|--------------:|------:|----------------:|-----------------------:|----------:|---------:|--------:|-----------:|
| XGBoost                               |             1 | 33294 |          0.011  |                 0.0114 |    0.9187 |   0.2005 |  0.0098 |     0.0428 |
| XGBoost                               |             2 | 33294 |          0.0196 |                 0.0169 |    0.9139 |   0.247  |  0.0168 |     0.0673 |
| XGBoost                               |             3 | 33294 |          0.0272 |                 0.026  |    0.9132 |   0.2823 |  0.0228 |     0.0861 |
| XGBoost                               |             4 | 33294 |          0.0342 |                 0.0358 |    0.9132 |   0.3119 |  0.028  |     0.1022 |
| XGBoost                               |             5 | 33294 |          0.0406 |                 0.0436 |    0.9124 |   0.3344 |  0.0327 |     0.1159 |
| XGBoost                               |             6 | 33294 |          0.0467 |                 0.0479 |    0.912  |   0.3563 |  0.0366 |     0.1272 |
| XGBoost                               |             7 | 33294 |          0.0525 |                 0.0525 |    0.9118 |   0.3781 |  0.0401 |     0.1374 |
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
| XGBoost                               |    0.9206 |   0.334  |  0.0267 |     0.097  |         nan      |

ETAS baseline fitted parameters: alpha=0.1, p=1.3, c_days=0.05, beta=0.1378, K=0.04671, neighbor_weight=0.07293, m_trig=4, train_nll=0.07578, fit_rows=344799

Skill of each model relative to each reference: Brier skill score (BSS = 1 - Brier/Brier_ref, >0 is better than the reference), information gain (difference in mean log-likelihood, nats per row and per positive event, >0 is better), and PR-AUC lift (ratio).

| model   | reference                             |   brier_skill_score |   info_gain_per_row |   info_gain_per_event |   pr_auc_lift |   roc_auc_delta |
|:--------|:--------------------------------------|--------------------:|--------------------:|----------------------:|--------------:|----------------:|
| XGBoost | Baseline: cell base rate              |              0.1599 |              0.0283 |                0.8542 |        2.4714 |          0.0834 |
| XGBoost | Baseline: recent-activity persistence |              0.0606 |              0.0092 |                0.2776 |        1.6212 |          0.0282 |
| XGBoost | Baseline: ETAS (Omori-Utsu)           |             -0.0219 |             -0      |               -0.0012 |        0.9857 |          0.0063 |

## 5. Best Model

**XGBoost**

XGBoost selected as best model: highest test-set ROC-AUC (0.9206), the primary tuning metric specified in the project proposal (GridSearchCV scoring='roc_auc').

| Metric | Value |
|---|---|
| ROC-AUC | 0.9206 |
| PR-AUC (Average Precision) | 0.3340 |
| Precision @ 0.5 | 0.0000 |
| Recall @ 0.5 | 0.0000 |
| F1 @ 0.5 | 0.0000 |
| Best F1 threshold | 0.1929 |
| F1 @ best threshold | 0.3496 |
| Brier score (calibration) | 0.0267 |
| Log-loss | 0.0970 |
| Confusion matrix @ 0.5 [[TN,FP],[FN,TP]] | [[225341, 0], [7717, 0]] |

Plots: `outputs/06_metrics/06_roc_curves.png`, `06_pr_curves.png`, `06_confusion_matrices.png`, `06_calibration_curves.png`, `06_feature_importance_<model>.png`.

## 6. Forecast Dashboard (Web App)

`08_webapp/` implements the proposal's last two pipeline steps - **forecast output -> early warning alert** - as a local interactive dashboard: a live risk map with a "days ahead" slider (1-7) that now shows a genuinely different, model-predicted probability at each position (see Section 4b - this required the multi-horizon target change in Section 1; an earlier version showed one repeated number at every slider position), plus a per-cell Gutenberg-Richter magnitude readout (most-likely / severe-scenario, not a single deterministic value). It reuses `scripts/04_feature_engineering.py`'s own functions to compute each active cell's current feature row (the one row the training matrix above deliberately omits, since its label isn't knowable yet), so it can never compute a feature differently than the models were trained on. Run with `python 08_webapp/app.py` -> http://127.0.0.1:5000 (no external API key required). See `08_webapp/README.md` for the full feature list.

## 7. Reproducing This Report

```
cd scripts
python 01_fetch_and_update_data.py
python 02_generate_profile_report.py
python 03_preprocess.py
python 04_feature_engineering.py
python 05_train_models.py
python 06_evaluate_models.py
python 07_generate_report.py
cd ../08_webapp && python app.py  # optional: forecast dashboard
```

See the top-level `README.md` for the full pipeline description.
