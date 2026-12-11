#!/usr/bin/env python
"""
app.py

Forecast dashboard. UI/interaction follows the third-party
reference app this project's dashboard was modeled on - title bar, single
world map, one "select future date" slider, 1-7 days out - kept as close
to that original as possible (see templates/index.html). That reference
project is not vendored here (it was never committed - third-party
material, not part of this deliverable). The DATA PULLING AND MODEL
BUILDING behind it is this project's own verified pipeline, not the
reference app's from-scratch-every-restart approach: see inference.py,
which reuses scripts/03_build_features.py's own feature code and
loads the best model stage 04 trained (lowest validation log-loss in
outputs/04_models/04_model_registry.json),
rather than retraining a fresh, unevaluated, untuned model blind on every
restart against only the last rolling month of all-magnitude data.

Slider semantics: the model predicts P(M>=4.5 event by day N) directly for
N = 1..7 - `horizon_day` is a real input feature the models were retrained
on (scripts/03_build_features.py), so moving the slider asks the SAME
today-snapshot a genuinely different question at each position ("risk by
tomorrow" vs. "risk by day 7"), rather than replaying one fixed-window
number (an earlier version of this project's target only had one 7-day
window total, so every slider position looked identical - see
inference.py's module docstring for the fix).

Map: Google Maps JS API, key read from webapp/.google_maps_key (see below).
Google has discontinued `google.maps.visualization.HeatmapLayer`, which the
reference app used, so each elevated-risk cell is drawn as one fixed-size
circle marker instead of a blended heatmap.

Run locally:
    pip install -r ../requirements.txt
    py -3.14 app.py
    -> http://127.0.0.1:5000
"""

from pathlib import Path

from flask import Flask, render_template, request

import inference

app = Flask(__name__)

# Which cells go on the map, and how. Every active cell whose calibrated
# probability is at least SHOW_PROB_MIN is drawn, sized by that probability
# on one fixed scale shared by all 7 horizons and coloured by magnitude band
# (static/js/risk-scale.js, whose PROB_MIN must equal this). The reference
# app's cutoff (p > 0.3) was tuned to uncalibrated scores; on calibrated
# probabilities almost no cell reaches it at horizon 1.
# An earlier version showed cells at >= 2x the average cell's probability
# for the selected horizon, as identical red dots. That cutoff rose with the
# base rate (~6x from day 1 to day 7), so about the same 70 cells passed it
# at every slider position and the map looked the same for all 7 days,
# although the forecast itself changes a lot. A fixed cutoff and a fixed
# size scale make that change visible.
SHOW_PROB_MIN = 0.02

# The reference app had its Google Maps API key written into the page source.
# This repo is public, so the key lives in an untracked local file instead
# (webapp/.google_maps_key, see .gitignore). Absent that file the page still
# renders - Google just shows its "for development purposes only" watermark.
_KEY_FILE = Path(__file__).resolve().parent / ".google_maps_key"
GOOGLE_MAPS_KEY = _KEY_FILE.read_text(encoding="utf-8").strip() if _KEY_FILE.exists() else ""


def get_earth_quake_estimates(horizon_day):
    """Slider value (1-7, "days ahead") -> a comma-separated run of
    `{location: new google.maps.LatLng(lat,lon), p: 0.1234, ml: 4.8, m: 5.6},`
    literals, injected raw into the template's getPoints() array, one circle
    marker per point: sized by p (probability), coloured by m.

    ml / m are inference.py's Gutenberg-Richter readouts for the cell
    (mag_likely / mag_severe): the magnitude an M4.5+ quake there would
    most likely have, and the one it has a 1-in-10 chance of reaching. They
    are not predicted by the model and do not depend on the horizon.

    A cell is included when its calibrated probability is at least
    SHOW_PROB_MIN (see the constant's comment)."""
    day_df, asof_date, horizon_end_date = inference.get_forecast(horizon_day=horizon_day)

    col = f"proba_{inference.BEST_MODEL_KEY}"
    points = ''
    for row in day_df.to_dict(orient="records"):
        p = row.get(col)
        if p is not None and p >= SHOW_PROB_MIN:
            points += (f"{{location: new google.maps.LatLng({row['cell_lat']},{row['cell_lon']}), "
                       f"p: {p:.4f}, ml: {row['mag_likely']:.1f}, m: {row['mag_severe']:.1f}}},")
    return points, asof_date, horizon_end_date


@app.route("/", methods=['POST', 'GET'])
def build_page():
    horizon_int = int(request.form.get('slider_date_horizon', 1)) if request.method == 'POST' else 1
    # The reference app's slider started at 0 ("today"), which has no
    # forecast window at all. Clamp into the model's real 1..7 horizons so
    # no value is dead (the slider itself now starts at 1).
    horizon_day = max(1, min(horizon_int, inference.FORECAST_HORIZON_DAYS))
    earthquake_horizon, asof_date, horizon_end_date = get_earth_quake_estimates(horizon_day)

    # Dates come from the forecast itself (the last day in the catalog), not
    # the wall clock: the reference labelled the slider "today + N", which is
    # wrong whenever the catalog has not been refreshed today.
    return render_template(
        'index.html',
        date_horizon=horizon_end_date.strftime('%d %b %Y'),
        asof_date=asof_date.strftime('%Y-%m-%d'),
        asof_label=asof_date.strftime('%d %b %Y'),
        earthquake_horizon=earthquake_horizon,
        current_value=horizon_day,
        days_out_to_predict=inference.FORECAST_HORIZON_DAYS,
        google_maps_key=GOOGLE_MAPS_KEY,
    )


if __name__ == "__main__":
    print("Precomputing today's forecast for all 7 horizon days from the trained pipeline "
          "(first load can take ~20s)...")
    inference.get_forecast()
    print("Ready. Starting Flask dev server on http://127.0.0.1:5000")
    app.run(debug=True, use_reloader=False)
