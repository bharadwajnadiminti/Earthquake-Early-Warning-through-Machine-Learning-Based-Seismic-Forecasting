# Earthquake Forecasting with Machine Learning

MSc Data Science project. For every 1° x 1° grid cell with enough seismic
history, forecast the probability of at least one **M4.5+ earthquake in the
next 1-7 days**, from the USGS catalog (2025-01-01 onward). Forecasts are
calibrated probabilities; magnitude is not predicted but read out from the
Gutenberg-Richter law.

Pipeline: data collection -> preprocessing -> features -> training ->
evaluation -> dashboard (early-warning view).

## Run

Python 3.14 (`py -3.14` on Windows).

```bash
pip install -r requirements.txt
cd scripts
py -3.14 01_fetch_data.py --start 2025-01-01   # first time; later runs need no args
py -3.14 02_preprocess.py
py -3.14 03_build_features.py
py -3.14 04_train_models.py      # use --skip nn / --skip adaboost_dt,adaboost_rf for quick runs
py -3.14 05_evaluate_models.py
py -3.14 06_backtest.py
py -3.14 07_generate_report.py   # -> outputs/07_report/07_final_report.md
cd ../webapp && py -3.14 app.py   # http://127.0.0.1:5000 (needs webapp/.google_maps_key)
```

## Layout

```
dataset/   USGS catalog (git-ignored; rebuilt by stage 01)
scripts/   pipeline stages 01-07, in run order, plus shared modules:
           forecast_data.py (split, wide matrix), baselines.py (cell rate, persistence, ETAS),
           metrics.py (scores, skill, week-block bootstrap CIs),
           calibration.py, model_search.py, model_registry.py, deep_models.py (Keras)
outputs/   one folder per stage (02-07), files prefixed with the stage number;
           large intermediates git-ignored
webapp/    Flask dashboard + tests
docs/      project proposal deck, report template, report/ (draft report + build_report.py)
```

## Method in one paragraph

Each (cell, day) row gets causal features (rolling counts, magnitudes,
energy, b-values, decay and neighbour activity, cell priors, Omori-Utsu
intensity, depth) and seven labels, one per horizon. Active cells are chosen
causally (no future data). Train / validation / test are fixed date ranges
with 7-day purges (`scripts/forecast_data.py`). Models: XGBoost and LightGBM
(random search over hyperparameters and horizon handling, incl. a
discrete-time hazard model), AdaBoost + Decision Tree / Random Forest, and
Keras MLP, 1D-CNN, GRU, LSTM, Bi-LSTM nets with a monotone 7-horizon head.
Every model is calibrated on validation; the best is chosen by validation
log-loss; all are scored on the test period against three baselines
(cell base rate, persistence, ETAS).

## Results

See `outputs/07_report/07_final_report.md` (generated) and
`outputs/05_metrics/`. Test period 2026-07-16 to 2026-10-14:

| Forecast | ROC-AUC | PR-AUC | Brier | Log-loss |
|---|---|---|---|---|
| GRU (selected on validation) | 0.923 | 0.353 | 0.0257 | 0.0943 |
| XGBoost (hazard) | 0.923 | 0.343 | 0.0259 | 0.0949 |
| ETAS baseline | 0.914 | 0.339 | 0.0261 | 0.0969 |
