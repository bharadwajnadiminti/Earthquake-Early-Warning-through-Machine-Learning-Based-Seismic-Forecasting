/*
 * Unit tests for static/js/risk-scale.js.
 *
 * Uses Node's built-in test runner (`node --test`) and assert module -
 * no npm install, no devDependencies, nothing to fall out of date. Run
 * from anywhere with:
 *     node --test webapp/tests/js/risk-scale.test.js
 */
const test = require('node:test');
const assert = require('node:assert/strict');
const {
  PROB_MIN, PROB_MAX, MAG_BANDS, scalePosition, radiusForProb, magBand, colorForMag,
} = require('../../static/js/risk-scale.js');

test('PROB_MIN matches the server-side display cutoff (app.py SHOW_PROB_MIN)', () => {
  assert.equal(PROB_MIN, 0.02);
  assert.equal(PROB_MAX, 0.5);
});

test('scalePosition is 0 at PROB_MIN, 1 at PROB_MAX and logarithmic in between', () => {
  assert.equal(scalePosition(PROB_MIN), 0);
  assert.equal(scalePosition(PROB_MAX), 1);
  assert.ok(Math.abs(scalePosition(0.1) - 0.5) < 1e-9); // 0.1 = sqrt(0.02 * 0.5)
});

test('radiusForProb is 4px at the cutoff and 14px at PROB_MAX', () => {
  assert.equal(radiusForProb(PROB_MIN), 4);
  assert.equal(radiusForProb(PROB_MAX), 14);
});

test('radiusForProb is monotonically non-decreasing as probability rises', () => {
  const samples = [0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8];
  for (let i = 1; i < samples.length; i++) {
    assert.ok(radiusForProb(samples[i]) >= radiusForProb(samples[i - 1]));
  }
});

test('radiusForProb clamps outside [PROB_MIN, PROB_MAX]', () => {
  assert.equal(radiusForProb(-5), radiusForProb(PROB_MIN));
  assert.equal(radiusForProb(100), radiusForProb(PROB_MAX));
});

test('radiusForProb tells a typical day-1 cell from the same cell on day 7 (0.05 vs 0.25)', () => {
  assert.ok(radiusForProb(0.25) - radiusForProb(0.05) >= 4);
});

test('MAG_BANDS are in ascending order with distinct colours', () => {
  for (let i = 1; i < MAG_BANDS.length; i++) {
    assert.ok(MAG_BANDS[i].min > MAG_BANDS[i - 1].min);
  }
  assert.equal(new Set(MAG_BANDS.map(b => b.color)).size, MAG_BANDS.length);
});

test('magBand puts each magnitude in the band that starts at or below it', () => {
  assert.equal(magBand(4.9).label, 'below M5.5');
  assert.equal(magBand(5.5).label, 'M5.5 - 6.0');   // a band includes its lower edge
  assert.equal(magBand(5.99).label, 'M5.5 - 6.0');
  assert.equal(magBand(6.2).label, 'M6.0 - 6.5');
  assert.equal(magBand(6.5).label, 'M6.5 - 7.0');
  assert.equal(magBand(7.7).label, 'M7.0 or more');
});

test('colorForMag gives different colours for different magnitude bands', () => {
  assert.notEqual(colorForMag(5.2), colorForMag(5.7));
  assert.notEqual(colorForMag(5.7), colorForMag(6.8));
  assert.equal(colorForMag(5.6), colorForMag(5.9));
});
