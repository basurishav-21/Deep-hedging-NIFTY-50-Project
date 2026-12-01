// Parity: the browser engine against the PyTorch reference (scripts/export_dashboard.py --fixtures)
// on the same 64 price paths, in float64. Run: node --test dashboard/tests/
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as E from '../src/engine.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const fx = JSON.parse(fs.readFileSync(path.join(here, 'fixtures.json'), 'utf8'));
const dataDir = path.join(here, '..', 'site', 'data');

function loadScript(file) {
  const ctx = { window: {} };
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(file, 'utf8'), ctx);
  return ctx.window;
}

const grid = E.makeTimeGrid(30, 365, 'authors');
const nPaths = fx.prices.length;
const prices = Float64Array.from(fx.prices.flat());
const maxAbs = (a, b) => { let m = 0; for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i])); return m; };

test('time grid reproduces the int((30/365)/(1/365)) truncation: 28 steps', () => {
  assert.equal(grid.nSteps, fx.grid.n_steps);
  assert.equal(grid.nSteps, 28);
  assert.ok(maxAbs(grid.times, fx.grid.times) < 1e-15);
});

test('erf matches double precision at reference points', () => {
  // erf values to 16 digits (Abramowitz & Stegun tables / mpmath)
  const ref = [[0.1, 0.1124629160182849], [0.5, 0.5204998778130465], [1, 0.8427007929497149],
    [2, 0.9953222650189527], [2.5, 0.9995930479825550], [3, 0.9999779095030014], [4, 0.9999999845827421]];
  for (const [x, v] of ref) assert.ok(Math.abs(E.erf(x) - v) < 2e-15, `erf(${x})`);
});

for (const option of ['european', 'lookback']) {
  test(`${option}: delta and gamma match PyTorch (lookback: autodiff vs hyper-dual)`, () => {
    const ref = fx.cases.find((c) => c.option === option && c.method === 'greeks');
    const d = [], g = [];
    for (let p = 0; p < nPaths; p++) {
      const st = E.decisionState(option, prices, p * (grid.nSteps + 1), grid, fx.sigma);
      d.push(...st.delta); g.push(...st.gamma);
    }
    assert.ok(maxAbs(d, ref.delta.flat()) < 1e-10, `delta ${maxAbs(d, ref.delta.flat())}`);
    assert.ok(maxAbs(g, ref.gamma.flat()) < 1e-8, `gamma ${maxAbs(g, ref.gamma.flat())}`);
  });
}

for (const c of fx.cases.filter((c) => c.method !== 'greeks')) {
  test(`${c.option} ${c.method} c${c.cost_index}: holdings and wealth match PyTorch to 1e-9`, () => {
    let model;
    if (c.method !== 'whalley_wilmott') {
      const key = `${c.method}_${c.option}_c${String(c.cost_index).padStart(2, '0')}`;
      const W = loadScript(path.join(dataDir, 'weights', `${key}.js`)).NDH_W[key];
      model = E.decodeModel(W.shapes, W.seeds['0']);
    }
    const { hedge } = E.hedgePaths({ method: c.method, option: c.option, prices, nPaths, grid,
      sigma: fx.sigma, cost: c.cost, model });
    const { wealth } = E.terminalWealth(c.option, prices, hedge, nPaths, grid, c.cost);
    const dh = maxAbs(hedge, c.hedge.flat()), dw = maxAbs(wealth, c.wealth);
    assert.ok(dh < 1e-9, `hedge differs by ${dh}`);
    assert.ok(dw < 1e-9, `wealth differs by ${dw}`);
  });
}

test('Monte Carlo check: browser band network at c = 5.5e-4 reproduces summary.csv price', () => {
  const rep = loadScript(path.join(dataDir, 'replication.js')).NDH.replication;
  const row = rep.summary.find((r) => r.option === 'european' && r.method === 'band' && r.cost_index === 11);
  const key = 'band_european_c11';
  const W = loadScript(path.join(dataDir, 'weights', `${key}.js`)).NDH_W[key];
  const N = 50000;
  const risks = [];
  for (const seed of ['0', '1', '2', '3', '4']) {
    const model = E.decodeModel(W.shapes, W.seeds[seed]);
    const r = E.rng(1000 + Number(seed));
    const pr = E.simulateGBM(N, 0.2, grid, r.normal);
    const { hedge } = E.hedgePaths({ method: 'band', option: 'european', prices: pr, nPaths: N, grid, sigma: 0.2, cost: row.cost, model });
    risks.push(E.entropicRisk(E.terminalWealth('european', pr, hedge, N, grid, row.cost).wealth).rho);
  }
  const mean = risks.reduce((a, b) => a + b, 0) / risks.length;
  // summary.csv: 5 seeds x 20 batches x 50,000 paths; ours: 5 x 50,000. Allow 4 standard errors
  // of a 50,000-path estimate averaged over 5 runs (batch sd about 2e-5 at this cost).
  assert.ok(Math.abs(mean - row.price) < 4e-5, `browser ${mean} vs summary ${row.price}`);
});
