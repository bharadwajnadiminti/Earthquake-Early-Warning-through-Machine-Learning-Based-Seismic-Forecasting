"""
Tests for app.py - the Flask routing layer on top of inference.py.

get_earth_quake_estimates's own branch logic (skip None, skip <= threshold,
keep > threshold) is tested with a monkeypatched inference.get_forecast so
it's deterministic and doesn't depend on today's live data happening to
contain a None probability (it normally won't - every trained model
produces a real float for every row - so without this, that branch would
simply never be exercised). Route tests (build_page) then separately prove
the real, warmed cache flows all the way through to a rendered page.
"""

import re
from pathlib import Path

import pandas as pd

import app as app_module
import inference

WEBAPP_DIR = Path(__file__).resolve().parent.parent
BEST_COL = f"proba_{inference.BEST_MODEL_KEY}"   # the column app.py reads (the registry's best model)


POINT_RE = re.compile(r"\{location: new google\.maps\.LatLng\((-?[\d.]+),(-?[\d.]+)\), "
                      r"p: ([\d.]+), ml: ([\d.]+), m: ([\d.]+)\},")


def parse_points(points):
    """The injected getPoints() literal -> [(lat, lon, p, ml, m), ...]; asserts
    nothing malformed sits between the points."""
    matches = list(POINT_RE.finditer(points))
    assert "".join(m.group(0) for m in matches) == points
    return [tuple(float(g) for g in m.groups()) for m in matches]


def test_display_cutoff_matches_the_js_colour_scale():
    js = (WEBAPP_DIR / "static" / "js" / "risk-scale.js").read_text(encoding="utf-8")
    js_min = float(re.search(r"var PROB_MIN = ([\d.]+);", js).group(1))
    assert app_module.SHOW_PROB_MIN == js_min == 0.02


def test_get_earth_quake_estimates_filters_none_and_low_probability(monkeypatch):
    fake_day_df = pd.DataFrame([
        {"cell_lat": 1.5, "cell_lon": 2.5, BEST_COL: None, "mag_likely": 4.8, "mag_severe": 5.5},  # missing -> skipped
        {"cell_lat": 3.5, "cell_lon": 4.5, BEST_COL: 0.01, "mag_likely": 4.8, "mag_severe": 5.5},  # below 0.02 -> skipped
        {"cell_lat": 5.5, "cell_lon": 6.5, BEST_COL: 0.9, "mag_likely": 4.84, "mag_severe": 6.36},  # kept
        {"cell_lat": 7.5, "cell_lon": 8.5, BEST_COL: 0.02, "mag_likely": 4.7, "mag_severe": 5.0},  # at the cutoff -> kept
    ])
    fake_asof_date = "FAKE_ASOF"
    fake_horizon_end = "FAKE_HORIZON_END"

    def fake_get_forecast(horizon_day=1, force_refresh=False):
        return fake_day_df, fake_asof_date, fake_horizon_end

    monkeypatch.setattr(app_module.inference, "get_forecast", fake_get_forecast)

    lat_lng, asof_date, horizon_end = app_module.get_earth_quake_estimates(1)

    # Exactly the literal the template's getPoints() expects, for the cells
    # at or above the cutoff and no others.
    assert lat_lng == ("{location: new google.maps.LatLng(5.5,6.5), p: 0.9000, ml: 4.8, m: 6.4},"
                       "{location: new google.maps.LatLng(7.5,8.5), p: 0.0200, ml: 4.7, m: 5.0},")
    assert asof_date == fake_asof_date
    assert horizon_end == fake_horizon_end


def test_get_earth_quake_estimates_all_missing_shows_nothing(monkeypatch):
    fake_day_df = pd.DataFrame([{"cell_lat": 1.5, "cell_lon": 2.5, BEST_COL: None}])
    monkeypatch.setattr(app_module.inference, "get_forecast",
                        lambda horizon_day=1, force_refresh=False: (fake_day_df, "A", "B"))
    lat_lng, _, _ = app_module.get_earth_quake_estimates(1)
    assert lat_lng == ""


def test_get_earth_quake_estimates_real_cache_stays_within_contract():
    # Uses the session-warmed real cache (see conftest.py) - proves the
    # function's contract holds against the actual trained pipeline, not
    # just a mock.
    lat_lng, asof_date, horizon_end = app_module.get_earth_quake_estimates(3)

    assert isinstance(lat_lng, str)
    points = parse_points(lat_lng)
    assert points
    assert all(-90 <= lat <= 90 and -180 <= lon <= 180 for lat, lon, *_ in points)
    assert all(app_module.SHOW_PROB_MIN <= p <= 1 for _, _, p, _, _ in points)
    # Gutenberg-Richter readouts: above the M4.5 threshold, "could reach" >= "most likely"
    assert all(4.5 <= ml <= m for *_, ml, m in points)
    assert (horizon_end - asof_date).days == 3


def test_get_earth_quake_estimates_different_horizons_can_differ():
    # Regression guard for the bug this project was built to fix: the
    # dashboard used to show an identical forecast at every "days ahead"
    # slider position because the model only had one fixed 7-day window.
    # horizon_day is now a real input feature, so day 1 and day 7 should
    # put a genuinely different set of cells on the map.
    lat_lng_1, asof_1, end_1 = app_module.get_earth_quake_estimates(1)
    lat_lng_7, asof_7, end_7 = app_module.get_earth_quake_estimates(7)

    assert asof_1 == asof_7               # same today-snapshot
    assert (end_7 - end_1).days == inference.FORECAST_HORIZON_DAYS - 1  # different horizon end dates
    assert lat_lng_1 != lat_lng_7         # NOT the same forecast replayed


def test_day_7_map_visibly_differs_from_day_1():
    # Regression guard for "the map looks the same for all 7 days": an
    # earlier cutoff (2x the day's average) rose with the base rate, so about
    # the same cells showed every day, all as identical dots. With a fixed
    # cutoff and size scale, day 7 must show more cells, and riskier ones.
    day1 = parse_points(app_module.get_earth_quake_estimates(1)[0])
    day7 = parse_points(app_module.get_earth_quake_estimates(7)[0])
    assert len(day7) > 1.25 * len(day1)
    assert sum(p >= 0.1 for _, _, p, _, _ in day7) > 3 * sum(p >= 0.1 for _, _, p, _, _ in day1)


def test_build_page_get_renders_default_slider_position(flask_client):
    resp = flask_client.get("/")
    assert resp.status_code == 200
    assert b"Earthquake Forecaster" in resp.data
    assert b"google.maps.SymbolPath.CIRCLE" in resp.data
    assert b"colorForMag(pt.m)" in resp.data
    assert b"js/risk-scale.js" in resp.data
    assert b"function getPoints()" in resp.data


def test_build_page_dates_come_from_the_forecast_not_the_wall_clock(flask_client):
    _, asof_date, end_3 = inference.get_forecast(horizon_day=3)
    resp = flask_client.post("/", data={"slider_date_horizon": "3"})
    assert f"catalog data up to {asof_date.strftime('%d %b %Y')}".encode() in resp.data
    assert f'id="label_slider_value">{end_3.strftime("%d %b %Y")}<'.encode() in resp.data
    assert f"new Date('{asof_date.strftime('%Y-%m-%d')}T00:00:00Z')".encode() in resp.data
    assert b'min="1"' in resp.data


def test_build_page_post_with_slider_value(flask_client):
    resp = flask_client.post("/", data={"slider_date_horizon": "3"})
    assert resp.status_code == 200
    assert b"new google.maps.LatLng(" in resp.data  # real forecast points injected


def test_build_page_never_leaks_a_hardcoded_api_key():
    """The reference app shipped a live Google Maps key in its page source.
    This project reads it from an untracked file instead, so the TEMPLATE must
    never contain a literal key - only the injected placeholder's value."""
    template = (WEBAPP_DIR / "templates" / "index.html").read_text(encoding="utf-8")
    assert "AIza" not in template, "a literal Google API key is committed in the template"
    assert "{{ google_maps_key }}" in template


def test_build_page_post_without_slider_value_defaults_to_one(flask_client):
    # request.form.get('slider_date_horizon', 1) falls back to 1 when the
    # field is absent entirely - shouldn't raise even though int(1) is
    # called on an already-int default rather than a submitted string.
    resp = flask_client.post("/", data={})
    assert resp.status_code == 200


def test_build_page_historical_route_removed(flask_client):
    # Regression guard: the "Historical replay" view was built, tried, and
    # deliberately removed again in this project's history - make sure it
    # doesn't quietly come back.
    resp = flask_client.get("/historical")
    assert resp.status_code == 404
