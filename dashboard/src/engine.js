// The paper's maths in the browser, mirroring src/ndh function by function (same names where
// possible). Pure functions on Float64Arrays; no DOM. Used by the page and by the parity tests,
// which check every result against the PyTorch code on the same price paths.
//
// Conventions follow src/ndh/market.py: a price array for one path has n_steps + 1 entries
// (t_0 ... t_n); a hedge has n_steps entries, entry i = units held over [t_i, t_{i+1}].

// ---------------------------------------------------------------- normal distribution (double precision)

const SQRT2 = Math.SQRT2;
const SQRT_2PI = Math.sqrt(2 * Math.PI);
const TWO_OVER_SQRT_PI = 2 / Math.sqrt(Math.PI);

/** erf to ~1e-15: Taylor series for |x| < 2.5, continued fraction for erfc beyond. */
export function erf(x) {
  if (x < 0) return -erf(-x);
  if (x < 2.5) {
    // erf(x) = 2/sqrt(pi) * sum_n (-1)^n x^(2n+1) / (n! (2n+1))
    let term = x, sum = x;
    const x2 = x * x;
    for (let n = 1; n < 200; n++) {
      term *= -x2 / n;
      const add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) < 1e-17 * Math.abs(sum)) break;
    }
    return TWO_OVER_SQRT_PI * sum;
  }
  return 1 - erfc(x);
}

/** erfc for x >= 2.5 by Lentz's continued fraction. */
function erfc(x) {
  // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + 1/2/(x + 1/(x + 3/2/(x + 2/(x + ...)))))
  const tiny = 1e-300;
  let f = x, C = x, D = 0;
  for (let n = 1; n < 500; n++) {
    const a = n / 2;
    D = x + a * D; if (Math.abs(D) < tiny) D = tiny; D = 1 / D;
    C = x + a / C; if (Math.abs(C) < tiny) C = tiny;
    const delta = C * D;
    f *= delta;
    if (Math.abs(delta - 1) < 1e-16) break;
  }
  return Math.exp(-x * x) / (Math.sqrt(Math.PI) * f);
}

export const normalCdf = (x) => 0.5 * (1 + erf(x / SQRT2));
export const normalPdf = (x) => Math.exp(-0.5 * x * x) / SQRT_2PI;

// ---------------------------------------------------------------- hyper-dual numbers (exact 1st and 2nd derivatives)
// [a, b, c, d] = a + b e1 + c e2 + d e1e2. Seeding x = [x, 1, 1, 0] gives f(x) = [f, f', f', f''].

const hd = (a, b = 0, c = 0, d = 0) => [a, b, c, d];
const hAdd = (x, y) => [x[0] + y[0], x[1] + y[1], x[2] + y[2], x[3] + y[3]];
const hSub = (x, y) => [x[0] - y[0], x[1] - y[1], x[2] - y[2], x[3] - y[3]];
const hScale = (x, k) => [x[0] * k, x[1] * k, x[2] * k, x[3] * k];
const hMul = (x, y) => [
  x[0] * y[0],
  x[0] * y[1] + x[1] * y[0],
  x[0] * y[2] + x[2] * y[0],
  x[0] * y[3] + x[1] * y[2] + x[2] * y[1] + x[3] * y[0],
];
const hFn = (x, f, f1, f2) => [f, f1 * x[1], f1 * x[2], f1 * x[3] + f2 * x[1] * x[2]];
const hLog = (x) => hFn(x, Math.log(x[0]), 1 / x[0], -1 / (x[0] * x[0]));
const hCdf = (x) => { const p = normalPdf(x[0]); return hFn(x, normalCdf(x[0]), p, -x[0] * p); };
const hPdf = (x) => { const p = normalPdf(x[0]); return hFn(x, p, -x[0] * p, (x[0] * x[0] - 1) * p); };

// ---------------------------------------------------------------- greeks (src/ndh/greeks.py)

const MIN_TAU = 1e-12;

export function europeanCallPrice(s, tau, sigma, K = 1) {
  const v = sigma * Math.sqrt(Math.max(tau, MIN_TAU));
  const d1 = (Math.log(s / K) + 0.5 * v * v) / v;
  return s * normalCdf(d1) - K * normalCdf(d1 - v);
}

export function europeanCallDelta(s, tau, sigma, K = 1) {
  const v = sigma * Math.sqrt(Math.max(tau, MIN_TAU));
  return normalCdf((Math.log(s / K) + 0.5 * v * v) / v);
}

export function europeanCallGamma(s, tau, sigma, K = 1) {
  const v = sigma * Math.sqrt(Math.max(tau, MIN_TAU));
  return normalPdf((Math.log(s / K) + 0.5 * v * v) / v) / (s * v);
}

/** Conze-Viswanathan fixed-strike lookback call, continuous monitoring, r = 0, on a hyper-dual S. */
function lookbackPriceHD(sHD, M, tau, sigma, K) {
  const L = Math.max(M, K);
  const v = sigma * Math.sqrt(Math.max(tau, MIN_TAU));
  const logSL = hLog(hScale(sHD, 1 / L));
  const d1 = hScale(hAdd(logSL, hd(0.5 * v * v)), 1 / v);
  const d2 = hSub(d1, hd(v));
  const lockedIn = hd(Math.max(M - K, 0));
  const callOnLevel = hSub(hMul(sHD, hCdf(d1)), hScale(hCdf(d2), L));
  const premium = hMul(sHD, hAdd(hMul(hCdf(d1), hAdd(logSL, hd(0.5 * v * v))), hScale(hPdf(d1), v)));
  return hAdd(hAdd(lockedIn, callOnLevel), premium);
}

export function lookbackCallPrice(s, M, tau, sigma, K = 1.03) {
  return lookbackPriceHD(hd(s), M, tau, sigma, K)[0];
}

/** Delta and gamma of the lookback price in S (M fixed): exact, as autodiff in PyTorch. */
export function lookbackCallDeltaGamma(s, M, tau, sigma, K = 1.03) {
  const r = lookbackPriceHD(hd(s, 1, 1, 0), M, tau, sigma, K);
  return [r[1], r[3]];
}

// ---------------------------------------------------------------- time grid and simulation (src/ndh/market.py)

/** mode "authors": int((T)/(dt)) points, as the authors' code (28 steps for 30 days); "paper": 30 steps. */
export function makeTimeGrid(maturityDays = 30, daysPerYear = 365, mode = 'authors') {
  const dt = 1 / daysPerYear;
  const maturity = maturityDays / daysPerYear;
  const nPoints = mode === 'paper' ? maturityDays + 1 : Math.trunc(maturity / dt);
  const times = Float64Array.from({ length: nPoints }, (_, i) => i * dt);
  return { dt, maturity, mode, times, nSteps: nPoints - 1 };
}

/** Seeded uniform generator (mulberry32) and standard normals (Box-Muller). */
export function rng(seed) {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  const normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let u = 0; while (u === 0) u = uniform();
    const v = uniform();
    const r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  };
  return { uniform, normal };
}

/** Price paths, (nPaths, nSteps + 1) row-major. "authors" grid reproduces their drift
 * (S = exp(sigma W - sigma^2 t / 2) with t running to T); "paper" uses the exact drift-free scheme. */
export function simulateGBM(nPaths, sigma, grid, normal, s0 = 1) {
  const n = grid.nSteps, w = n + 1, sq = Math.sqrt(grid.dt);
  const out = new Float64Array(nPaths * w);
  for (let p = 0; p < nPaths; p++) {
    const o = p * w;
    out[o] = s0;
    if (grid.mode === 'authors') {
      let W = 0;
      for (let i = 1; i <= n; i++) {
        W += sq * normal();
        const t = (grid.maturity * i) / n; // linspace(0, T, n + 1)
        out[o + i] = s0 * Math.exp(sigma * W - 0.5 * sigma * sigma * t);
      }
    } else {
      for (let i = 1; i <= n; i++) {
        out[o + i] = out[o + i - 1] * Math.exp(sigma * sq * normal() - 0.5 * sigma * sigma * grid.dt);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- options (src/ndh/options.py)

export const STRIKES = { european: 1.0, lookback: 1.03 };

/** Per-path quantities at every decision time: features I_t, delta, gamma, running max. */
export function decisionState(option, prices, o, grid, sigma) {
  const n = grid.nSteps, K = STRIKES[option];
  const feats = [], delta = new Float64Array(n), gamma = new Float64Array(n);
  let maxS = -Infinity, maxLogM = -Infinity;
  for (let i = 0; i < n; i++) {
    const s = prices[o + i];
    const tau = grid.maturity - grid.times[i];
    const logm = Math.log(s / K);
    maxS = Math.max(maxS, s);
    maxLogM = Math.max(maxLogM, logm);
    if (option === 'european') {
      feats.push([logm, tau, sigma]);
      delta[i] = europeanCallDelta(s, tau, sigma, K);
      gamma[i] = europeanCallGamma(s, tau, sigma, K);
    } else {
      feats.push([logm, tau, sigma, maxLogM]);
      const [d, g] = lookbackCallDeltaGamma(s, maxS, tau, sigma, K);
      delta[i] = d; gamma[i] = g;
    }
  }
  return { feats, delta, gamma };
}

export function payoff(option, prices, o, n) {
  const K = STRIKES[option];
  if (option === 'european') return Math.max(prices[o + n] - K, 0);
  let m = -Infinity; for (let i = 0; i <= n; i++) m = Math.max(m, prices[o + i]);
  return Math.max(m - K, 0);
}

// ---------------------------------------------------------------- networks (src/ndh/hedgers)

/** Decode the exported weights (float32, base64) into layers {W, b, nIn, nOut}. */
export function decodeModel(shapes, b64) {
  const bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const f32 = new Float32Array(bytes.buffer);
  const layers = [];
  let k = 0;
  for (const [nOut, nIn] of shapes) {
    const W = Float64Array.from(f32.subarray(k, k + nOut * nIn)); k += nOut * nIn;
    const b = Float64Array.from(f32.subarray(k, k + nOut)); k += nOut;
    layers.push({ W, b, nIn, nOut });
  }
  if (k !== f32.length) throw new Error('weight vector length does not match shapes');
  return layers;
}

/** Eq. (8): ReLU hidden layers, linear output. Reuses two scratch buffers per model. */
export function mlp(layers, x) {
  if (!layers._buf) {
    const wmax = Math.max(...layers.map((l) => Math.max(l.nIn, l.nOut)));
    layers._buf = [new Float64Array(wmax), new Float64Array(wmax)];
    layers._in = new Float64Array(layers[0].nIn);
  }
  const inp = layers._in; // always a Float64Array: keeps the loop monomorphic (fast)
  for (let c = 0; c < inp.length; c++) inp[c] = x[c];
  let src = inp, dst = layers._buf[0], flip = 0;
  for (let l = 0; l < layers.length; l++) {
    const { W, b, nIn, nOut } = layers[l];
    const last = l === layers.length - 1;
    for (let r = 0; r < nOut; r++) {
      let acc = b[r];
      const row = r * nIn;
      for (let c = 0; c < nIn; c++) acc += W[row + c] * src[c];
      dst[r] = last || acc > 0 ? acc : 0;
    }
    src = dst; flip ^= 1; dst = layers._buf[flip];
  }
  return src; // valid until the next call
}

const leaky = (x) => (x >= 0 ? x : 0.01 * x);

/** Eq. (13), with the paper's rule for an inverted band. */
export function clamp(x, lower, upper) {
  if (lower > upper) return 0.5 * (lower + upper);
  return Math.min(Math.max(x, lower), upper);
}

/** Eq. (12): band edges at a state. */
export function bandEdges(layers, feats, delta) {
  const out = mlp(layers, feats);
  return [delta - leaky(out[0]), delta + leaky(out[1])];
}

/** Eq. (20): Whalley-Wilmott half-width. */
export const wwHalfWidth = (s, gamma, cost, lam = 1) => Math.cbrt((1.5 * cost * s * gamma * gamma) / lam);

/**
 * Hedge every path with one method. Returns {hedge, lower, upper} (each nPaths x nSteps; bands
 * only for band strategies). method: 'band' | 'feedforward' | 'whalley_wilmott' | 'delta' | 'no_hedge'.
 */
export function computeStates(option, prices, nPaths, grid, sigma) {
  const w = grid.nSteps + 1, states = new Array(nPaths);
  for (let p = 0; p < nPaths; p++) states[p] = decisionState(option, prices, p * w, grid, sigma);
  return states;
}

export function hedgePaths({ method, option, prices, nPaths, grid, sigma, cost = 0, lam = 1, model, states }) {
  const n = grid.nSteps, w = n + 1;
  const hedge = new Float64Array(nPaths * n);
  const lower = new Float64Array(nPaths * n), upper = new Float64Array(nPaths * n);
  for (let p = 0; p < nPaths; p++) {
    const o = p * w, q = p * n;
    if (method === 'no_hedge') continue;
    const st = states ? states[p] : decisionState(option, prices, o, grid, sigma);
    let h = 0;
    for (let i = 0; i < n; i++) {
      let lo, hi;
      if (method === 'band') {
        [lo, hi] = bandEdges(model, st.feats[i], st.delta[i]);
        h = clamp(h, lo, hi);
      } else if (method === 'feedforward') {
        { const f = st.feats[i]; const x = f.length === 3 ? [f[0], f[1], f[2], h] : [f[0], f[1], f[2], f[3], h]; h = st.delta[i] + Math.tanh(mlp(model, x)[0]); }
      } else if (method === 'whalley_wilmott') {
        const half = wwHalfWidth(prices[o + i], st.gamma[i], cost, lam);
        lo = st.delta[i] - half; hi = st.delta[i] + half;
        h = clamp(h, lo, hi);
      } else if (method === 'delta') {
        h = st.delta[i];
      }
      hedge[q + i] = h;
      if (lo !== undefined) { lower[q + i] = lo; upper[q + i] = hi; }
    }
  }
  return { hedge, lower, upper };
}

// ---------------------------------------------------------------- P&L and risk (src/ndh/pnl.py, risk.py)

/** Eq. (4) per path, with its parts: {wealth, payoff, gains, cost}. */
export function terminalWealth(option, prices, hedge, nPaths, grid, cost) {
  const n = grid.nSteps, w = n + 1;
  const wealth = new Float64Array(nPaths), pay = new Float64Array(nPaths);
  const gains = new Float64Array(nPaths), costs = new Float64Array(nPaths);
  for (let p = 0; p < nPaths; p++) {
    const o = p * w, q = p * n;
    let g = 0, c = 0, prev = 0;
    for (let i = 0; i < n; i++) {
      const h = hedge[q + i];
      g += h * (prices[o + i + 1] - prices[o + i]);
      c += cost * prices[o + i] * Math.abs(h - prev);
      prev = h;
    }
    const z = payoff(option, prices, o, n);
    pay[p] = z; gains[p] = g; costs[p] = c;
    wealth[p] = -z + g - c;
  }
  return { wealth, payoff: pay, gains, cost: costs };
}

/** Entropic risk rho = log E[exp(-lam P)] / lam via log-sum-exp, with the paper's loss
 * E[exp(-lam P)] and a delta-method standard error of rho. */
export function entropicRisk(wealth, lam = 1) {
  const n = wealth.length;
  let m = -Infinity;
  for (let i = 0; i < n; i++) m = Math.max(m, -lam * wealth[i]);
  let s = 0, s2 = 0;
  for (let i = 0; i < n; i++) { const e = Math.exp(-lam * wealth[i] - m); s += e; s2 += e * e; }
  const meanE = s / n;
  const rho = (m + Math.log(meanE)) / lam;
  const varE = Math.max(s2 / n - meanE * meanE, 0) * (n / Math.max(n - 1, 1));
  const se = n > 1 ? Math.sqrt(varE / n) / (lam * meanE) : NaN;
  return { rho, loss: Math.exp(m) * meanE, se };
}
