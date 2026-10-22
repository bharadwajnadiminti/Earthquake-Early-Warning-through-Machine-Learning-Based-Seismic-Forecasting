# 08_webapp: forecast dashboard

Flask page showing today's forecast on a Google Map: a slider picks the
horizon (1-7 days ahead) and cells with elevated probability are drawn on
the map. Probabilities are the calibrated output of the best model in
`outputs/05_models/05_model_registry.json` (lowest validation log-loss).

`inference.py` computes today's features with `scripts/04_feature_engineering.py`'s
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
