// Pure illustration-state tests. These do not validate engineering calculations.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const sourceRoot = path.resolve(__dirname, '../assets/js');
const sandbox = vm.createContext({ window: {} });
function load(filename) {
  vm.runInContext(fs.readFileSync(path.join(sourceRoot, filename), 'utf8'), sandbox, { filename });
}
load('project-scene-kit.js');

const scenarios = [
  {
    file: 'fault-scene.js', global: 'FaultScene', type: 'fault',
    manual: ['signals', 'features', 'classified'],
    boundaries: [[0, 'signals'], [3.999, 'signals'], [4, 'features'], [7.999, 'features'], [8, 'classified'], [11.999, 'classified'], [12, 'signals'], [16, 'features']],
  },
  {
    file: 'forecast-scene.js', global: 'ForecastScene', type: 'forecast',
    manual: ['history', 'horizon', 'forecast'],
    boundaries: [[0, 'history'], [2.999, 'history'], [3, 'horizon'], [5.999, 'horizon'], [6, 'forecast'], [11.999, 'forecast'], [12, 'history'], [15, 'horizon']],
  },
];

for (const scenario of scenarios) {
  load(scenario.file);
  const renderer = sandbox.window[scenario.global];
  assert.ok(renderer, `${scenario.file} must expose ${scenario.global}`);
  assert.equal(typeof renderer.draw, 'function');
  assert.deepEqual(Array.from(renderer.types), [scenario.type]);
  assert.equal(renderer.getStage(), scenario.manual[0], `${scenario.type}: omitted options should select the initial stage`);
  for (const [time, expected] of scenario.boundaries) {
    assert.equal(renderer.getStage({ time, state: 'auto' }), expected, `${scenario.type}: Auto at ${time}s`);
    assert.equal(renderer.getStage({ time, state: 'not-a-stage' }), expected, `${scenario.type}: invalid state at ${time}s should fall back to Auto`);
    assert.equal(renderer.getStage({ time }), expected, `${scenario.type}: omitted state at ${time}s should use Auto`);
    assert.equal(typeof renderer.labels[expected], 'string', `${scenario.type}: ${expected} needs a readable phase label`);
    assert.ok(renderer.labels[expected].trim());
  }
  for (const state of scenario.manual) {
    for (const time of [0, 3, 6, 10, 19, 24]) {
      assert.equal(renderer.getStage({ time, state }), state, `${scenario.type}: manual ${state} should not advance with time`);
    }
  }
  for (const time of [-1, -12, NaN, Infinity, -Infinity]) {
    assert.equal(renderer.getStage({ time, state: 'auto' }), scenario.manual[0], `${scenario.type}: invalid time should normalize to zero`);
  }
  console.log(`PASS: ${scenario.type} deterministic stages, cycle boundaries, labels, manual selection, and invalid inputs.`);
}

// Exercise the public draw path with a recorder in place of the bitmap painter.
// The production renderer owns the transition state, including pause and resume.
const fieldSource = fs.readFileSync(path.join(sourceRoot, 'cinematic-fields.js'), 'utf8');
const fieldExport = 'window.CinematicFields = Object.freeze(';
assert.equal(fieldSource.split(fieldExport).length, 2);
vm.runInContext(fieldSource.replace(fieldExport, `
  drawField = (ctx, view, time, weights) => { ctx.weights = weights.slice(); };
  ${fieldExport}`), sandbox);
const ctx = { save() {}, restore() {}, clearRect() {} };
function blend(mode, time, options = {}) {
  sandbox.window.CinematicFields.draw(ctx, { width: 1280, height: 900, mode, time, ...options });
  return Array.from(ctx.weights, weight => Math.round(weight * 1000) / 1000);
}
assert.deepEqual(blend('grid', 2), [1, 0, 0]);
assert.deepEqual(blend('knowledge', 2), [1, 0, 0]);
assert.deepEqual(blend('knowledge', 2.3), [0.5, 0.5, 0]);
assert.deepEqual(blend('learning', 2.3), [0.5, 0.5, 0], 'Rapid changes must start with the displayed blend');
assert.deepEqual(blend('learning', 2.6), [0.25, 0.25, 0.5]);
assert.deepEqual(blend('learning', 2.6, { paused: true }), [0, 0, 1]);
assert.deepEqual(blend('learning', 2.61), [0, 0, 1], 'Play must not resurrect the outgoing image');
assert.deepEqual(blend('knowledge', 2.62, { reducedMotion: true }), [0, 1, 0]);
assert.deepEqual(blend('knowledge', 2.63), [0, 1, 0]);
assert.deepEqual(blend('grid', 3), [0, 1, 0]);
assert.deepEqual(blend('grid', 3.6), [1, 0, 0]);
console.log('PASS: hero transitions, rapid changes, pause, resume and reduced motion.');
