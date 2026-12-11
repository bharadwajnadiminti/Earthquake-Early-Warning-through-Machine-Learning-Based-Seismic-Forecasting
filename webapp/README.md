# webapp: forecast dashboard

Flask page showing the latest forecast on a Google Map: a slider picks the
horizon (1-7 days after the last day in the catalog) and every cell with at
least a 2% chance of an M4.5+ quake is drawn as a dot. Dot size is that
probability, on one scale for all 7 days; dot colour is the magnitude band
a quake there could reach (Gutenberg-Richter, 1-in-10 chance; not predicted
by the model). Hovering a dot shows the numbers. Probabilities are the
calibrated output of the best model in
`outputs/04_models/04_model_registry.json` (lowest validation log-loss).

To forecast from the newest data, refresh the catalog first (stages 01-02;
no retraining needed, the dashboard computes its own features):
`cd ../scripts && py -3.14 01_fetch_data.py && py -3.14 02_preprocess.py`.

`inference.py` computes today's features with `scripts/03_build_features.py`'s
own functions and predicts with `scripts/model_registry.py`, the same code
the evaluation stage scores, so the dashboard cannot drift from what was
trained and tested.

## Run

```bash
pip install -r ../requirements.txt
echo YOUR_KEY > .google_maps_key     # your own Google Maps JavaScript API key, one line
py -3.14 app.py                      # http://127.0.0.1:5000
```

## Test

```bash
py -3.14 -m pytest --cov=. --cov-branch      # app.py + inference.py, 100% line and branch
node --test tests/js/risk-scale.test.js
```
