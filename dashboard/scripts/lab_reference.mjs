// Large-sample reference risk for the two non-learned hedgers in the Lab (delta hedge, no hedge),
// at every trained cost, on the same authors' grid. Writes site/data/labref.js.
// The networks' reference comes from the replication's summary.csv; these two have no row there.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as E from '../src/engine.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const data = path.join(here, '..', 'site', 'data');
const window = {};
new Function('window', fs.readFileSync(path.join(data, 'replication.js'), 'utf8'))(window);
const costs = window.NDH.replication.costs;
const N = 200000, BATCHES = 5;
const grid = E.makeTimeGrid(30, 365, 'authors');
const out = { n_paths: N * BATCHES, seeds: Array.from({ length: BATCHES }, (_, i) => 1000 + i), european: {}, lookback: {} };
for (const option of ['european', 'lookback']) {
  const acc = { delta: costs.map(() => []), no_hedge: costs.map(() => []) };
  for (const seed of out.seeds) {
    const r = E.rng(seed);
    const prices = E.simulateGBM(N, 0.2, grid, r.normal);
    const states = E.computeStates(option, prices, N, grid, 0.2);
    for (const method of ['delta', 'no_hedge']) {
      costs.forEach((cost, ci) => {
        if (method === 'no_hedge' && ci > 0) { acc.no_hedge[ci].push(acc.no_hedge[0].at(-1)); return; }
        const { hedge } = E.hedgePaths({ method, option, prices, nPaths: N, grid, sigma: 0.2, cost, states });
        acc[method][ci].push(E.entropicRisk(E.terminalWealth(option, prices, hedge, N, grid, cost).wealth, 1).rho);
      });
    }
  }
  for (const m of ['delta', 'no_hedge']) {
    out[option][m] = acc[m].map((v) => {
      const mean = v.reduce((a, b) => a + b, 0) / v.length;
      const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1));
      return { rho: +mean.toFixed(7), se: +(sd / Math.sqrt(v.length)).toFixed(7) };
    });
  }
}
fs.writeFileSync(path.join(data, 'labref.js'), `window.NDH=window.NDH||{};window.NDH["labref"]=${JSON.stringify(out)};\n`);
console.log('labref', out.european.no_hedge[0], out.european.delta[11], out.lookback.no_hedge[0]);
