/*
 * risk-scale.js
 *
 * How each forecast cell's marker is drawn by templates/index.html:
 *   size   = chance of an M4.5+ quake by the selected date (radiusForProb)
 *   colour = magnitude band the quake could reach (colorForMag)
 *
 * Pulled out of the page's inline <script> into its own file for one
 * reason: it's the one piece of this page's JS that's pure logic (no DOM,
 * no Google Maps) - so it's the one piece that can be unit tested directly
 * with plain Node (see tests/js/risk-scale.test.js) instead of only ever
 * being checked by eye in a browser screenshot.
 *
 * Loaded as a plain browser <script> (defines globals) AND as a CommonJS
 * module for the Node test file - the `typeof module` guard at the
 * bottom is the only thing that makes that dual use possible.
 */

// The size scale is FIXED, the same for all 7 horizons, so a cell that is
// riskier on day 7 than on day 1 really is drawn bigger.
// PROB_MIN is also the server-side display cutoff (app.py SHOW_PROB_MIN):
// cells below it are never sent to the page.
var PROB_MIN = 0.02;
// Probabilities at or above this get the largest marker.
var PROB_MAX = 0.5;

// Position of p on the size scale, 0..1. Logarithmic, because the shown
// probabilities span 2% to ~60%: on a linear scale everything below ~10%
// (most cells on day 1) would get the same smallest dot.
function scalePosition(p) {
  var c = Math.max(PROB_MIN, Math.min(PROB_MAX, p));
  return Math.log(c / PROB_MIN) / Math.log(PROB_MAX / PROB_MIN);
}

function radiusForProb(p) {
  return 4 + 10 * scalePosition(p); // 4px at the cutoff, 14px at PROB_MAX
}

// Magnitude bands for the "could reach" magnitude (inference.py
// mag_severe: the Gutenberg-Richter magnitude an M4.5+ quake in that cell
// has a 1-in-10 chance of reaching). Each band starts at `min`; discrete
// bands, as on USGS maps, so a colour reads as one magnitude range.
var MAG_BANDS = [
  {min: -Infinity, label: 'below M5.5', color: '#fdd835'},
  {min: 5.5, label: 'M5.5 - 6.0', color: '#fb8c00'},
  {min: 6.0, label: 'M6.0 - 6.5', color: '#e53935'},
  {min: 6.5, label: 'M6.5 - 7.0', color: '#8e24aa'},
  {min: 7.0, label: 'M7.0 or more', color: '#311b92'},
];

function magBand(m) {
  var band = MAG_BANDS[0];
  MAG_BANDS.forEach(function (b) { if (m >= b.min) band = b; });
  return band;
}

function colorForMag(m) {
  return magBand(m).color;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    PROB_MIN: PROB_MIN, PROB_MAX: PROB_MAX, MAG_BANDS: MAG_BANDS,
    scalePosition: scalePosition, radiusForProb: radiusForProb, magBand: magBand, colorForMag: colorForMag,
  };
}
