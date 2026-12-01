// Hedging Lab computation, off the main thread. Receives settings and model weights; returns
// prices, holdings, bands and wealth for every hedger as transferable typed arrays.
import * as E from './engine.js';

export function runLab({ option, cost, n, simSeed, models }) {
  const grid = E.makeTimeGrid(30, 365, 'authors');
  const r = E.rng(simSeed);
  const prices = E.simulateGBM(n, 0.2, grid, r.normal);
  const states = E.computeStates(option, prices, n, grid, 0.2);
  const out = { prices, nSteps: grid.nSteps, results: {} };
  const methods = ['band', 'feedforward', 'whalley_wilmott', 'delta', 'no_hedge'];
  for (const method of methods) {
    const model = models[method] ? E.decodeModel(models[method].shapes, models[method].b64) : undefined;
    const { hedge, lower, upper } = E.hedgePaths({ method, option, prices, nPaths: n, grid, sigma: 0.2, cost, model, states });
    const tw = E.terminalWealth(option, prices, hedge, n, grid, cost);
    const risk = E.entropicRisk(tw.wealth, 1);
    out.results[method] = { hedge, lower: method === 'band' || method === 'whalley_wilmott' ? lower : null,
      upper: method === 'band' || method === 'whalley_wilmott' ? upper : null, ...tw, risk };
  }
  return out;
}

if (typeof self !== 'undefined' && typeof self.postMessage === 'function' && typeof window === 'undefined') {
  self.onmessage = (ev) => {
    const t0 = Date.now();
    try {
      const out = runLab(ev.data);
      const transfer = [out.prices.buffer];
      for (const r of Object.values(out.results)) {
        for (const k of ['hedge', 'lower', 'upper', 'wealth', 'payoff', 'gains', 'cost']) if (r[k]) transfer.push(r[k].buffer);
      }
      self.postMessage({ ok: true, out, ms: Date.now() - t0, id: ev.data.id }, transfer);
    } catch (e) {
      self.postMessage({ ok: false, error: String(e), id: ev.data.id });
    }
  };
}
