// The page: data bindings, ten chapters of charts, the Hedging Lab. Every value drawn here comes
// from window.NDH (written by scripts/export_dashboard.py) or is computed by engine.js.
import * as d3 from 'd3';
import * as E from './engine.js';
import { runLab } from './worker.js';

const D = window.NDH || {};
const R = D.replication || { status: 'pending' };
const N = D.nifty || {};
const F = D.findings || {};
const M = D.meta || {};
const READY = R.status === 'ready';

const tv = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const COL = { get band() { return tv('--band'); }, feedforward: '#f47230', whalley_wilmott: '#00b894', get delta() { return tv('--delta'); }, get no_hedge() { return tv('--nohedge'); } };
const LABEL = { band: 'Band network', feedforward: 'Feed-forward', whalley_wilmott: 'Whalley–Wilmott', delta: 'Delta hedge', no_hedge: 'No hedge' };
const SHAPE = { band: d3.symbolCircle, feedforward: d3.symbolSquare, whalley_wilmott: d3.symbolTriangle };
const GRID = E.makeTimeGrid(30, 365, 'authors');
const isLab = (el) => !!el.closest('.lab');

// ---------------------------------------------------------------- formatting

const SUP = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };
const sup = (n) => String(n).split('').map((ch) => SUP[ch] ?? ch).join('');
export function fmtSci(x, digits = 1) {
  if (x === 0) return '0';
  if (x == null || !isFinite(x)) return 'n/a';
  const e = Math.floor(Math.log10(Math.abs(x)));
  const m = x / 10 ** e;
  return `${m.toFixed(digits)}×10${sup(e)}`;
}
const f6 = (x) => (x == null || !isFinite(x) ? 'n/a' : x.toFixed(6));
const f3 = (x) => (x == null || !isFinite(x) ? 'n/a' : x.toFixed(3));
const int = d3.format(',');
const signed = (x, d = 6) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function verdictClass(v) {
  if (!v) return 'pending';
  if (v.startsWith('holds partly') || v.startsWith('mostly') || v.startsWith('holds, at')) return 'warn';
  if (v.startsWith('holds') || v.startsWith('reproduced') || v === 'band network clearly less risky') return 'ok';
  if (v === 'no clear difference') return 'warn';
  if (v === 'pending') return 'pending';
  return 'bad';
}
const tag = (v) => `<span class="tag ${verdictClass(v)}">${esc(v || 'pending')}</span>`;

// ---------------------------------------------------------------- tooltip

const tip = document.getElementById('tooltip');
function showTip(html, ev) {
  tip.innerHTML = html;
  tip.style.opacity = 1;
  const x = Math.min(ev.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
  const y = Math.min(ev.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
  tip.style.left = `${x}px`; tip.style.top = `${y}px`;
}
const hideTip = () => { tip.style.opacity = 0; };

// ---------------------------------------------------------------- chart frame and helpers

function frame(el, height, margin = { top: 12, right: 16, bottom: 34, left: 52 }, label = '') {
  el.innerHTML = '';
  const width = Math.max(280, Math.round(el.clientWidth || 640));
  const svg = d3.select(el).append('svg').attr('class', 'chart').attr('viewBox', `0 0 ${width} ${height}`)
    .attr('width', width).attr('height', height).attr('role', 'img').attr('aria-label', label);
  const g = svg.append('g').attr('transform', `translate(${margin.left},${margin.top})`);
  return { svg, g, w: width - margin.left - margin.right, h: height - margin.top - margin.bottom, width, margin };
}

function axes(f, x, y, { xFmt, yFmt, xTicks = 6, yTicks = 5, xLabel, yLabel, grid = true } = {}) {
  xTicks = Math.max(2, Math.min(xTicks, Math.floor(f.w / 55)));
  if (grid) {
    f.g.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(yTicks).tickSize(-f.w).tickFormat(''));
  }
  const ax = f.g.append('g').attr('class', 'axis').attr('transform', `translate(0,${f.h})`).call(d3.axisBottom(x).ticks(xTicks, xFmt).tickSizeOuter(0));
  if (xFmt && typeof xFmt === 'function') ax.call(d3.axisBottom(x).ticks(xTicks).tickFormat(xFmt).tickSizeOuter(0));
  const ay = f.g.append('g').attr('class', 'axis').call(d3.axisLeft(y).ticks(yTicks).tickFormat(yFmt || null).tickSizeOuter(0));
  ay.select('.domain').remove();
  if (xLabel) f.g.append('text').attr('class', 'axis-label').attr('x', f.w).attr('y', f.h + 30).attr('text-anchor', 'end').text(xLabel);
  if (yLabel) f.g.append('text').attr('class', 'axis-label').attr('x', 0).attr('y', -2).attr('text-anchor', 'start').attr('dy', '-0.2em').text(yLabel);
}

const logCostAxisFmt = (d) => fmtSci(d, 0).replace(/^1×/, '');
const COST_TICKS = [5e-5, 1e-4, 5e-4, 1e-3, 5e-3];
function logXAxis(f, x, label) {
  f.g.append('g').attr('class', 'axis').attr('transform', `translate(0,${f.h})`).call(d3.axisBottom(x).tickValues(COST_TICKS.filter((t) => t >= x.domain()[0] && t <= x.domain()[1])).tickFormat(logCostAxisFmt).tickSizeOuter(0));
  if (label) f.g.append('text').attr('class', 'axis-label').attr('x', f.w).attr('y', f.h + 30).attr('text-anchor', 'end').text(label);
}
function logTicks(lo, hi) { const out = []; for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) for (const m of [1, 2, 5]) { const v = m * 10 ** e; if (v >= lo && v <= hi) out.push(v); } return out; }

/** Re-render on width change; lazy first render when the element nears the viewport. */
const renderers = new Map();
const ro = new ResizeObserver((entries) => {
  for (const e of entries) {
    const r = renderers.get(e.target);
    if (r && r.ready && Math.abs(e.contentRect.width - r.lastW) > 4) { r.lastW = e.contentRect.width; r.fn(); }
  }
});
const io = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    const r = renderers.get(e.target);
    if (r && !r.ready) { r.ready = true; r.lastW = e.target.clientWidth; r.init(); }
    io.unobserve(e.target);
  }
}, { rootMargin: '600px 0px' });
function rerenderAll() { for (const r of renderers.values()) if (r.ready) r.fn(); }
function setupTheme() {
  const btn = document.getElementById('theme-toggle');
  if (!btn) return;
  const label = () => { const dark = document.documentElement.getAttribute('data-theme') === 'dark'; btn.textContent = dark ? 'Light' : 'Dark'; btn.setAttribute('aria-pressed', String(dark)); };
  label();
  btn.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('ndh-theme', next); } catch (e) { /* storage unavailable: theme lasts for this visit */ }
    label(); rerenderAll();
  });
  // follow the system setting live, unless the reader has chosen one
  window.matchMedia?.('(prefers-color-scheme: dark)').addEventListener?.('change', (e) => {
    let saved = null; try { saved = localStorage.getItem('ndh-theme'); } catch (err) { /* ignore */ }
    if (saved) return;
    document.documentElement.setAttribute('data-theme', e.matches ? 'dark' : 'light'); label(); rerenderAll();
  });
}
setupTheme();
function chart(id, init, fn) {
  const el = document.getElementById(id);
  if (!el) return;
  renderers.set(el, { init, fn: fn || init, ready: false, lastW: 0 });
  ro.observe(el); io.observe(el);
}

function seg(id, onChange) {
  const el = document.getElementById(id);
  if (!el) return { value: null };
  const state = { value: el.querySelector('[aria-pressed="true"]')?.dataset.v };
  el.addEventListener('click', (ev) => {
    const b = ev.target.closest('button');
    if (!b || b.disabled) return;
    el.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    state.value = b.dataset.v; onChange(state.value);
  });
  return state;
}

function dataTable(container, title, cols, rows) {
  const det = document.createElement('details');
  det.className = 'data-toggle';
  det.innerHTML = `<summary>${esc(title)}</summary><table class="t"><thead><tr>${cols.map((c) => `<th class="${c.n ? 'n' : ''}">${esc(c.h)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${cols.map((c) => `<td class="${c.n ? 'n' : ''}">${esc(c.f(r))}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  container.appendChild(det);
}

function pendingPanel(what, waiting, rule) {
  return `<div class="pending-panel"><b>Pending: ${esc(what)}.</b><br>Waiting for ${esc(waiting)}. Once the files exist, <code>python scripts/export_dashboard.py</code> fills this section with no code change.${rule ? `<br><br>Rule fixed in advance: ${esc(rule)}` : ''}</div>`;
}

// ---------------------------------------------------------------- model weights (lazy, works from file://)

const wcache = {};
function loadWeights(key) {
  if (!wcache[key]) {
    wcache[key] = new Promise((resolve, reject) => {
      if (window.NDH_W && window.NDH_W[key]) return resolve(window.NDH_W[key]);
      const s = document.createElement('script');
      s.src = `data/weights/${key}.js`;
      s.onload = () => (window.NDH_W && window.NDH_W[key] ? resolve(window.NDH_W[key]) : reject(new Error(key)));
      s.onerror = () => reject(new Error(`missing weights ${key}`));
      document.head.appendChild(s);
    });
  }
  return wcache[key];
}
const mcache = {};
async function getModel(method, option, ci, seed) {
  const key = `${method}_${option}_c${String(ci).padStart(2, '0')}`;
  const mk = `${key}|${seed}`;
  if (!mcache[mk]) {
    const W = await loadWeights(key);
    mcache[mk] = { layers: E.decodeModel(W.shapes, W.seeds[String(seed)]), shapes: W.shapes, b64: W.seeds[String(seed)] };
  }
  return mcache[mk];
}

// ---------------------------------------------------------------- data accessors

const costs = R.costs || [];
const settings = R.settings || {};
const ledger = R.ledger || [];
const L = Object.fromEntries(ledger.map((l) => [l.id, l]));
const summaryRow = (option, method, ci) => (R.summary || []).find((r) => r.option === option && r.method === method && r.cost_index === ci);

// ---------------------------------------------------------------- bindings in the copy

function bindText() {
  const windows = (N.windows || []).length;
  const B2 = L['match-B2']?.detail;
  const conv = (R.convergence || []).find((c) => c.option === 'european' && c.cost_index === 11);
  const ww0 = summaryRow('european', 'whalley_wilmott', 0);
  const p0paper = (R.paper?.B2 || []).find((r) => r.cost === 0);
  const vals = {
    lam: settings.lam, n_iterations: settings.n_iterations && int(settings.n_iterations), n_paths: settings.n_paths && int(settings.n_paths),
    n_eval: settings.n_eval, windows: windows || 'n/a', trading_days: N.data ? int(N.data.trading_days) : 'n/a',
    first_day: N.data?.first_day, last_day: N.data?.last_day, tests: M.repo?.tests_collected ?? 'n/a',
    paper_p0: p0paper ? f6(p0paper.band) : 'n/a', our_p0: (summaryRow('european', 'band', 0)) ? f6(summaryRow('european', 'band', 0).price) : 'n/a',
  };
  document.querySelectorAll('[data-b]').forEach((el) => { const v = vals[el.dataset.b]; if (v != null) el.textContent = v; });

  const jobs = (R.per_seed || []).length;
  const nets = (R.per_seed || []).filter((r) => r.method !== 'whalley_wilmott').length;
  const facts = document.getElementById('facts');
  if (facts) {
    facts.innerHTML = `Built from <span class="num">${int(jobs)}</span> training-and-scoring runs (<span class="num">${int(nets)}</span> trained networks) on free GPUs, <span class="num">${vals.tests}</span> automated tests, and <span class="num">${vals.trading_days}</span> NSE trading days. Replication results in; NIFTY results ${N.backtest?.status === 'ready' ? 'in' : 'pending'}.`;
  }
  const lede = document.getElementById('rep-lede');
  if (lede && READY) {
    const lo = L['lowest-loss-european']?.detail, lb = L['lowest-loss-lookback']?.detail;
    lede.innerHTML = `The band network had the lower loss at <span class="num">${lo.better}/${lo.n}</span> costs for the European option and <span class="num">${lb.better}/${lb.n}</span> for the lookback, learned to stop hedging at high cost, and converged in <span class="num">${conv?.band ?? 'n/a'}</span> iterations where the feed-forward network needed <span class="num">${conv?.feedforward ?? 'n/a'}</span>. But only <span class="num">${B2?.within}/${B2?.n}</span> cells of the paper's price table are within two standard errors of ours, so the exact numbers are <b>not reproduced within error</b>. Both facts are reported below; the second is explained in chapter 05.`;
  }
  const rail = document.getElementById('rail-meta');
  const meta = `Data exported ${esc(M.exported_at || 'n/a')}<br>Repository ${esc(M.repo?.git || 'n/a')}`;
  if (rail) rail.innerHTML = meta;
  const bm = document.getElementById('build-meta');
  if (bm) bm.innerHTML = `${meta} · schema v${M.schema_version || '?'} · ${Object.entries(M.sources || {}).map(([k, v]) => `${esc(k)} ${esc(v)}`).join(' · ')}`;
  const es = document.getElementById('eng-src');
  if (es) es.textContent = `Exported ${M.exported_at || ''} from commit ${M.repo?.git || 'n/a'}`;
}

// ---------------------------------------------------------------- ledger

function niftyVerdictText() {
  const sim = N.simulation, bt = N.backtest;
  if (bt?.status !== 'ready') return 'Calibration is complete (chapter 07); the simulation and backtest verdicts are pending Kaggle session 2 and will appear here without any change to this page.';
  const cm = bt.variants.main.comparisons;
  const nh = cm.filter((c) => c.versus === 'no_hedge');
  const peers = cm.filter((c) => c.versus === 'feedforward' || c.versus === 'whalley_wilmott');
  const dlt = cm.filter((c) => c.versus === 'delta');
  const simTxt = sim?.status === 'ready' ? `In a simulated market with NIFTY's volatility the paper's result holds (band ≤ feed-forward at ${sim.verdicts.european.better}/${sim.verdicts.european.n} costs, European; ${sim.verdicts.lookback.better}/${sim.verdicts.lookback.n}, lookback). ` : '';
  return `${simTxt}On ${cm[0]?.windows ?? ''} real months the band network is clearly less risky than not hedging (${nh.filter((c) => verdictClass(c.verdict) === 'ok').length}/${nh.length}), shows no clear difference from the feed-forward network or Whalley–Wilmott (${peers.filter((c) => /no clear/.test(c.verdict)).length}/${peers.length}), and against delta hedging is clearly more risky in ${dlt.filter((c) => /more risky/.test(c.verdict)).length}/${dlt.length} cases, no clear difference in the rest. It trades less; at India's low costs that saving is too small to show up as lower risk in this many months.`;
}

function nifityLedgerRows() {
  const rows = [];
  const sim = N.simulation;
  if (sim?.status === 'ready') {
    for (const o of ['european', 'lookback']) {
      const v = sim.verdicts[o];
      rows.push({ claim: `NIFTY-calibrated simulation, ${o}: band network has the lowest loss`, rule: 'band ≤ feed-forward at ≥ 90% of costs, never worse by > 2 standard errors', result: `lower at ${v.better}/${v.n} costs`, verdict: v.verdict, source: 'results/nifty_sim/summary.csv' });
    }
  } else {
    rows.push({ claim: 'NIFTY-calibrated simulation: band network has the lowest loss', rule: 'band ≤ feed-forward at ≥ 90% of costs, never worse by > 2 standard errors', result: 'waiting for Kaggle session 2', verdict: 'pending', source: 'results/nifty_sim/' });
  }
  const bt = N.backtest;
  if (bt?.status === 'ready') {
    for (const c of bt.variants.main.comparisons.filter((c) => c.option === 'european' && c.hedge_price === 'spot')) {
      rows.push({ claim: `Real NIFTY months (European, spot): band network less risky than ${LABEL[c.versus] || c.versus}`, rule: '95% paired bootstrap interval of the risk difference', result: `${signed(c.difference)} [${signed(c.low)}, ${signed(c.high)}]`, verdict: c.verdict, source: 'results/backtest/comparisons.csv' });
    }
  } else {
    rows.push({ claim: 'Real NIFTY months: band network less risky than each benchmark', rule: '95% paired bootstrap interval of the risk difference', result: 'waiting for Kaggle session 2 and backtest_nifty.py', verdict: 'pending', source: 'results/backtest/' });
  }
  return rows;
}

function renderLedgers() {
  const rows = [...ledger.map((l) => ({ ...l, group: 'Replication' })), ...nifityLedgerRows().map((r) => ({ ...r, group: 'NIFTY 50' }))];
  const tally = (list) => {
    const c = d3.rollup(list, (v) => v.length, (r) => verdictClass(r.verdict));
    return ['ok', 'warn', 'bad', 'pending'].filter((k) => c.get(k)).map((k) => `${c.get(k)} ${{ ok: 'hold', warn: 'partial', bad: 'not reproduced', pending: 'pending' }[k]}`).join(' · ');
  };
  const compact = document.getElementById('ledger-compact');
  if (compact) {
    const short = [
      ['Band network has the lowest loss', ['lowest-loss-european', 'lowest-loss-lookback']],
      ['It learns not to hedge at high cost', ['no-hedge-european', 'no-hedge-lookback']],
      ['It trains faster', ['faster-european-11', 'faster-european-21', 'faster-lookback-11', 'faster-lookback-21']],
      ['Price spread grows like c^(2/3)', ['scaling-band', 'scaling-feedforward', 'scaling-whalley_wilmott']],
      ["Our numbers match the paper's tables", ['match-B1', 'match-B2']],
    ];
    const nl = nifityLedgerRows();
    compact.innerHTML = `<div class="head"><h3 style="margin:0">Verdicts, against rules fixed in advance</h3><span class="tally">${esc(tally(rows))}</span></div>
      <table class="t"><thead><tr><th>Claim</th><th>Evidence</th><th>Verdict</th></tr></thead><tbody>
      ${short.map(([name, ids]) => { const ls = ids.map((i) => L[i]).filter(Boolean); const worst = ls.map((l) => l.verdict).sort((a, b) => ['bad', 'warn', 'ok', 'pending'].indexOf(verdictClass(a)) - ['bad', 'warn', 'ok', 'pending'].indexOf(verdictClass(b)))[0]; return `<tr><td class="claim-cell">${esc(name)}</td><td class="small">${esc([...new Set(ls.map((l) => l.result))].join('; '))}</td><td>${tag(worst)}</td></tr>`; }).join('')}
      ${nl.map((r) => `<tr><td class="claim-cell">${esc(r.claim)}</td><td class="small">${esc(r.result)}</td><td>${tag(r.verdict)}</td></tr>`).join('')}
      </tbody></table><p class="small" style="margin-top:10px">Full ledger with rules and source files in chapter <a href="#replication">04</a>.</p>`;
  }
  const full = document.getElementById('ledger-full');
  if (full) full.classList.add('ledger-stack');
  if (full) {
    full.innerHTML = `<div class="head"><span class="tally">${esc(tally(rows))}</span></div><table class="t"><thead><tr><th>Claim</th><th>Rule, fixed in advance</th><th>Our result</th><th>Verdict</th></tr></thead><tbody>
      ${rows.map((r) => `<tr><td class="claim-cell">${esc(r.claim)}<span class="src">${esc(r.source)}</span></td><td class="small">${esc(r.rule)}</td><td class="small">${esc(r.result)}</td><td>${tag(r.verdict)}</td></tr>`).join('')}</tbody></table>`;
  }
  const fin = document.getElementById('verdict-final');
  if (fin) {
    const rep = ledger;
    const holds = rep.filter((l) => verdictClass(l.verdict) === 'ok').length;
    fin.innerHTML = `<p><b>Replication.</b> ${holds} of ${rep.length} pre-registered checks hold: the band network beats the feed-forward network, stops hedging when trading is too dear, follows the c<sup>2/3</sup> law, and converges in ${d3.min((R.convergence || []).map((c) => c.band))}–${d3.max((R.convergence || []).map((c) => c.band))} iterations where the feed-forward network needs ${d3.min((R.convergence || []).map((c) => c.feedforward ?? Infinity))} or more. The exact table values are not reproduced within error: the benchmark column's gap is traced to a narrower band than Eq. 20 (chapter 05); the networks' gap matches the drift in the authors' public code in sign and size, which a drift-free rerun will test.</p>
      <p><b>NIFTY 50.</b> ${niftyVerdictText()}</p>
      <p class="small">Each verdict is quoted exactly as <code>scripts/make_report.py</code> computes it. None has been softened or upgraded.</p>`;
  }
}

// ---------------------------------------------------------------- 00 hero: the learned band (V1)

function heroChart() {
  const cost = document.getElementById('hero-cost'), days = document.getElementById('hero-days'), seed = document.getElementById('hero-seed');
  const el = document.getElementById('chart-hero');
  let token = 0;
  async function draw() {
    const ci = +cost.value, i = +days.value, s = +seed.value;
    document.getElementById('hero-cost-o').textContent = costs.length ? fmtSci(costs[ci]) : '';
    const daysLeft = 30 - i;
    document.getElementById('hero-days-o').textContent = `${daysLeft} d`;
    const dl = document.querySelector('[data-b="days_left"]'); if (dl) dl.textContent = daysLeft;
    document.getElementById('hero-seed-o').textContent = s;
    const my = ++token;
    let model;
    try { model = await getModel('band', 'european', ci, s); } catch (e) { el.innerHTML = pendingPanel('model weights', 'scripts/export_dashboard.py'); return; }
    if (my !== token) return;
    const tau = GRID.maturity - GRID.times[i], sig = 0.2, c = costs[ci];
    const xs = d3.range(-0.1, 0.10001, 0.0025);
    const pts = xs.map((m) => {
      const S = Math.exp(m), delta = E.europeanCallDelta(S, tau, sig), gamma = E.europeanCallGamma(S, tau, sig);
      const [lo, hi] = E.bandEdges(model.layers, [m, tau, sig], delta);
      const w = E.wwHalfWidth(S, gamma, c);
      return { m, delta, lo, hi, wlo: delta - w, whi: delta + w };
    });
    const f = frame(el, 340, { top: 14, right: 20, bottom: 36, left: 46 }, 'Learned no-transaction band against log-moneyness');
    const x = d3.scaleLinear().domain([-0.1, 0.1]).range([0, f.w]);
    const lo = d3.min(pts, (p) => Math.min(p.lo, p.wlo, 0)), hi = d3.max(pts, (p) => Math.max(p.hi, p.whi, 1));
    const y = d3.scaleLinear().domain([Math.max(lo - 0.05, -1.6), Math.min(hi + 0.05, 2.6)]).nice().range([f.h, 0]);
    axes(f, x, y, { xLabel: 'log-moneyness log(S/K)', yLabel: 'hedge ratio (units held)', xTicks: 8 });
    f.g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(0)).attr('y2', y(0)).attr('stroke', tv('--hairline-strong'));
    f.g.append('path').datum(pts).attr('fill', COL.band).attr('fill-opacity', 0.16)
      .attr('d', d3.area().x((p) => x(p.m)).y0((p) => y(Math.min(p.lo, p.hi))).y1((p) => y(Math.max(p.lo, p.hi))));
    for (const k of ['lo', 'hi']) f.g.append('path').datum(pts).attr('fill', 'none').attr('stroke', COL.band).attr('stroke-width', 1.5).attr('d', d3.line().x((p) => x(p.m)).y((p) => y(p[k])));
    for (const k of ['wlo', 'whi']) f.g.append('path').datum(pts).attr('fill', 'none').attr('stroke', COL.whalley_wilmott).attr('stroke-width', 1.5).attr('stroke-dasharray', '5 4').attr('d', d3.line().x((p) => x(p.m)).y((p) => y(p[k])));
    f.g.append('path').datum(pts).attr('fill', 'none').attr('stroke', COL.delta).attr('stroke-width', 1.5).attr('d', d3.line().x((p) => x(p.m)).y((p) => y(p.delta)));
    const atm = pts.find((p) => Math.abs(p.m) < 1e-9);
    const contains0 = atm.lo <= 0 && 0 <= atm.hi;
    document.getElementById('hero-readout').innerHTML = `At the money: band <b>[${f3(atm.lo)}, ${f3(atm.hi)}]</b> around delta <b>${f3(atm.delta)}</b>; Whalley–Wilmott [${f3(atm.wlo)}, ${f3(atm.whi)}]. ${contains0 ? 'The band contains zero: a hedger who starts with no position never trades here.' : 'A hedger starting flat buys up to the lower edge.'}`;
  }
  [cost, days, seed].forEach((e) => e.addEventListener('input', draw));
  chart('chart-hero', draw, draw);
}

// ---------------------------------------------------------------- 01 problem (V2)

function problemChart() {
  const slider = document.getElementById('p-cost');
  let seed = 7;
  const grid = E.makeTimeGrid(30, 365, 'paper');
  let prices;
  const newPath = () => { const r = E.rng(seed); prices = E.simulateGBM(1, 0.2, grid, r.normal); };
  newPath();
  const costOf = (v) => (v === 0 ? 0 : Math.exp(-10 + (5 * v) / 100));
  function draw() {
    const c = costOf(+slider.value);
    document.getElementById('p-cost-o').textContent = fmtSci(c);
    const { hedge } = E.hedgePaths({ method: 'delta', option: 'european', prices, nPaths: 1, grid, sigma: 0.2 });
    const n = grid.nSteps;
    const cum = [0]; let prev = 0, tot = 0;
    for (let i = 0; i < n; i++) { tot += c * prices[i] * Math.abs(hedge[i] - prev); prev = hedge[i]; cum.push(tot); }
    const tw = E.terminalWealth('european', prices, hedge, 1, grid, c);
    const el = document.getElementById('chart-problem');
    const width = el.clientWidth || 640;
    el.innerHTML = '';
    const panels = [
      { key: 'S', h: 140, label: 'index level S (start = 1)', data: Array.from(prices), dom: null },
      { key: 'h', h: 120, label: 'units held (delta)', data: Array.from(hedge), step: true },
      { key: 'c', h: 120, label: 'cumulative cost', data: cum },
    ];
    const x = d3.scaleLinear().domain([0, n]).range([0, width - 52 - 16]);
    for (const p of panels) {
      const div = document.createElement('div'); el.appendChild(div);
      const f = frame(div, p.h, { top: 16, right: 16, bottom: p.key === 'c' ? 34 : 18, left: 52 }, p.label);
      const ext = d3.extent(p.data);
      const y = d3.scaleLinear().domain(p.key === 'c' ? [0, Math.max(ext[1], 1e-6)] : p.key === 'h' ? [0, 1] : [Math.min(ext[0], 0.97), Math.max(ext[1], 1.03)]).nice().range([f.h, 0]);
      f.g.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(3).tickSize(-f.w).tickFormat(''));
      if (p.key === 'c') {
        f.g.append('g').attr('class', 'axis').attr('transform', `translate(0,${f.h})`).call(d3.axisBottom(x).ticks(6).tickSizeOuter(0));
        f.g.append('text').attr('class', 'axis-label').attr('x', f.w).attr('y', f.h + 30).attr('text-anchor', 'end').text('trading day');
      }
      f.g.append('g').attr('class', 'axis').call(d3.axisLeft(y).ticks(3).tickFormat(p.key === 'c' ? (d) => fmtSci(d, 0) : null)).select('.domain').remove();
      f.g.append('text').attr('class', 'axis-label').attr('x', 0).attr('y', -4).text(p.label);
      if (p.key === 'S') f.g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(1)).attr('y2', y(1)).attr('stroke', tv('--nohedge')).attr('stroke-dasharray', '3 3');
      if (p.key === 'S') f.g.append('text').attr('class', 'note').attr('x', f.w).attr('y', y(1) - 4).attr('text-anchor', 'end').text('strike K = 1');
      const line = p.step ? d3.line().x((_, i) => x(i)).y((d) => y(d)).curve(d3.curveStepAfter) : d3.line().x((_, i) => x(i)).y((d) => y(d));
      const data = p.step ? [...p.data, p.data[p.data.length - 1]] : p.data;
      f.g.append('path').datum(data).attr('fill', 'none').attr('stroke', p.key === 'c' ? COL.feedforward : COL.delta).attr('stroke-width', 1.5).attr('d', line);
    }
    document.getElementById('p-readout').innerHTML = `Payoff owed <b>${f6(tw.payoff[0])}</b> · hedge gains <b>${signed(tw.gains[0])}</b> · trading cost <b>${f6(tw.cost[0])}</b> · final wealth P <b>${signed(tw.wealth[0])}</b> (normalised; 0.01 = 1% of the index)`;
  }
  slider.addEventListener('input', draw);
  document.getElementById('p-path').addEventListener('click', () => { seed += 1; newPath(); draw(); });
  chart('chart-problem', draw, draw);
}

// ---------------------------------------------------------------- 02 response probe (V3)

function responseChart() {
  const cost = document.getElementById('r-cost'), mm = document.getElementById('r-m'), days = document.getElementById('r-days');
  let token = 0;
  async function draw() {
    const ci = +cost.value, m = +mm.value, i = +days.value;
    document.getElementById('r-cost-o').textContent = costs.length ? fmtSci(costs[ci]) : '';
    document.getElementById('r-m-o').textContent = m.toFixed(3);
    document.getElementById('r-days-o').textContent = `${30 - i} d`;
    const my = ++token;
    const [band, ff] = await Promise.all([getModel('band', 'european', ci, 0), getModel('feedforward', 'european', ci, 0)]);
    if (my !== token) return;
    const tau = GRID.maturity - GRID.times[i], S = Math.exp(m), delta = E.europeanCallDelta(S, tau, 0.2);
    const [bl, bu] = E.bandEdges(band.layers, [m, tau, 0.2], delta);
    const hs = d3.range(-0.5, 1.5001, 0.01);
    const pts = hs.map((h) => ({ h, b: E.clamp(h, bl, bu), f: delta + Math.tanh(E.mlp(ff.layers, [m, tau, 0.2, h])[0]) }));
    const f = frame(document.getElementById('chart-response'), 320, { top: 14, right: 20, bottom: 36, left: 46 }, 'Tomorrow’s holding against today’s holding');
    const x = d3.scaleLinear().domain([-0.5, 1.5]).range([0, f.w]);
    const y = d3.scaleLinear().domain([-0.5, 1.5]).range([f.h, 0]);
    axes(f, x, y, { xLabel: 'holding today δₜ', yLabel: 'holding tomorrow δₜ₊₁' });
    f.g.append('line').attr('x1', x(-0.5)).attr('y1', y(-0.5)).attr('x2', x(1.5)).attr('y2', y(1.5)).attr('stroke', tv('--hairline-strong')).attr('stroke-dasharray', '4 4');
    if (bl <= bu) f.g.append('rect').attr('x', x(Math.max(bl, -0.5))).attr('width', Math.max(0, x(Math.min(bu, 1.5)) - x(Math.max(bl, -0.5)))).attr('y', 0).attr('height', f.h).attr('fill', COL.band).attr('fill-opacity', 0.07);
    f.g.append('path').datum(pts).attr('fill', 'none').attr('stroke', COL.feedforward).attr('stroke-width', 1.75).attr('d', d3.line().x((p) => x(p.h)).y((p) => y(p.f)));
    f.g.append('path').datum(pts).attr('fill', 'none').attr('stroke', COL.band).attr('stroke-width', 2.25).attr('d', d3.line().x((p) => x(p.h)).y((p) => y(p.b)));
    f.g.append('text').attr('class', 'note').attr('x', x(Math.max(bl, -0.5)) + 4).attr('y', 12).text('no-trade band');
    const cursor = f.g.append('line').attr('y1', 0).attr('y2', f.h).attr('stroke', tv('--ink')).attr('stroke-width', 1).attr('opacity', 0);
    f.svg.on('mousemove', (ev) => {
      const [px] = d3.pointer(ev, f.g.node()); const h = Math.max(-0.5, Math.min(1.5, x.invert(px)));
      const p = pts[Math.round((h + 0.5) / 0.01)]; cursor.attr('x1', x(p.h)).attr('x2', x(p.h)).attr('opacity', 1);
      showTip(`today ${f3(p.h)}<br>band network → ${f3(p.b)}<br>feed-forward → ${f3(p.f)}`, ev);
    }).on('mouseleave', () => { hideTip(); cursor.attr('opacity', 0); });
    document.getElementById('r-readout').innerHTML = `Delta <b>${f3(delta)}</b>; band <b>[${f3(bl)}, ${f3(bu)}]</b>. Starting flat (δ = 0), the band network moves to <b>${f3(E.clamp(0, bl, bu))}</b>, the feed-forward network to <b>${f3(pts[50].f)}</b>.`;
  }
  [cost, mm, days].forEach((e) => e.addEventListener('input', draw));
  chart('chart-response', draw, draw);
}

// ---------------------------------------------------------------- 03 HJB schematic (V4) and WW calculator (V5)

function hjbChart() {
  const s = document.getElementById('h-c');
  function draw() {
    const c = +s.value; document.getElementById('h-c-o').textContent = c.toFixed(2);
    const f = frame(document.getElementById('chart-hjb'), 280, { top: 18, right: 20, bottom: 36, left: 46 }, 'Schematic: buy and sell pressure against the holding');
    const x = d3.scaleLinear().domain([-1.2, 1.2]).range([0, f.w]);
    const y = d3.scaleLinear().domain([-1.4, 2.4]).range([f.h, 0]);
    f.g.append('rect').attr('x', x(-c)).attr('width', x(c) - x(-c)).attr('y', 0).attr('height', f.h).attr('fill', COL.band).attr('fill-opacity', 0.08);
    axes(f, x, y, { xLabel: 'holding δ (centred on the frictionless optimum)', yLabel: 'pressure', xTicks: 5, yTicks: 4 });
    f.g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(0)).attr('y2', y(0)).attr('stroke', tv('--ink'));
    const xs = [-1.2, 1.2];
    f.g.append('path').datum(xs).attr('stroke', tv('--ink')).attr('stroke-width', 2).attr('fill', 'none').attr('d', d3.line().x((d) => x(d)).y((d) => y(d + c)));
    f.g.append('path').datum(xs).attr('stroke', tv('--nohedge')).attr('stroke-width', 2).attr('fill', 'none').attr('d', d3.line().x((d) => x(d)).y((d) => y(-d + c)));
    f.g.append('text').attr('class', 'dlabel').attr('x', x(1.15)).attr('y', y(1.15 + c) - 6).attr('text-anchor', 'end').attr('fill', tv('--ink')).text('buy pressure');
    f.g.append('text').attr('class', 'dlabel').attr('x', x(-1.15)).attr('y', y(1.15 + c) - 6).attr('fill', tv('--muted')).text('sell pressure');
    for (const [v, t] of [[-c, 'b_l'], [c, 'b_u']]) {
      f.g.append('circle').attr('cx', x(v)).attr('cy', y(0)).attr('r', 3.5).attr('fill', COL.band);
      f.g.append('text').attr('class', 'dlabel').attr('x', x(v)).attr('y', y(0) + 16).attr('text-anchor', 'middle').attr('fill', COL.band).text(t);
    }
    f.g.append('text').attr('class', 'note').attr('x', x(-1.15)).attr('y', y(-1.1)).text('← buy: buy pressure < 0');
    f.g.append('text').attr('class', 'note').attr('x', x(1.15)).attr('y', y(-1.1)).attr('text-anchor', 'end').text('sell: sell pressure < 0 →');
    if (c > 0.12) f.g.append('text').attr('class', 'note').attr('x', x(0)).attr('y', y(-0.6)).attr('text-anchor', 'middle').text('do nothing');
  }
  s.addEventListener('input', draw);
  chart('chart-hjb', draw, draw);
}

function wwChart() {
  const ids = ['w-c', 'w-m', 'w-d', 'w-l'].map((i) => document.getElementById(i));
  function draw() {
    const c = Math.exp(+ids[0].value), m = +ids[1].value, dd = +ids[2].value, lam = +ids[3].value;
    document.getElementById('w-c-o').textContent = fmtSci(c);
    document.getElementById('w-m-o').textContent = m.toFixed(3);
    document.getElementById('w-d-o').textContent = `${dd} d`;
    document.getElementById('w-l-o').textContent = lam.toFixed(2);
    const tau = dd / 365, S = Math.exp(m), delta = E.europeanCallDelta(S, tau, 0.2), gamma = E.europeanCallGamma(S, tau, 0.2);
    const w = E.wwHalfWidth(S, gamma, c, lam);
    const f = frame(document.getElementById('chart-ww'), 260, { top: 14, right: 24, bottom: 36, left: 56 }, 'Whalley–Wilmott half-width against cost');
    const x = d3.scaleLog().domain([Math.exp(-10), Math.exp(-5)]).range([0, f.w]);
    const cs = d3.range(-10, -4.99, 0.05).map(Math.exp);
    const ws = cs.map((cc) => E.wwHalfWidth(S, gamma, cc, lam));
    const y = d3.scaleLog().domain([d3.min(ws) * 0.8, d3.max(ws) * 1.25]).range([f.h, 0]);
    const yt = logTicks(...y.domain());
    f.g.append('g').attr('class', 'grid').call(d3.axisLeft(y).tickValues(yt).tickSize(-f.w).tickFormat(''));
    f.g.append('g').attr('class', 'axis').call(d3.axisLeft(y).tickValues(yt).tickFormat(d3.format('.2~f')).tickSizeOuter(0)).select('.domain').remove();
    f.g.append('text').attr('class', 'axis-label').attr('x', 0).attr('y', -2).attr('dy', '-0.2em').text('half-width w (log)');
    logXAxis(f, x, 'cost rate c (log)');
    f.g.append('path').datum(cs).attr('fill', 'none').attr('stroke', COL.whalley_wilmott).attr('stroke-width', 2).attr('d', d3.line().x((cc) => x(cc)).y((_, i) => y(ws[i])));
    f.g.append('circle').attr('cx', x(c)).attr('cy', y(w)).attr('r', 5).attr('fill', COL.whalley_wilmott);
    f.g.append('text').attr('class', 'note').attr('x', x(Math.exp(-9.6))).attr('y', y(ws[8]) - 10).text('slope 1/3 on log axes');
    document.getElementById('w-readout').innerHTML = `Δ <b>${f3(delta)}</b> · Γ <b>${f3(gamma)}</b> · half-width <b>${f3(w)}</b> · band <b>[${f3(delta - w)}, ${f3(delta + w)}]</b>`;
  }
  ids.forEach((e) => e.addEventListener('input', draw));
  chart('chart-ww', draw, draw);
}

// ---------------------------------------------------------------- 04 replication: Figure 2 (V7)

function fig2Chart() {
  if (!READY) { document.getElementById('chart-fig2').innerHTML = pendingPanel('replication results', 'Kaggle session 1'); return; }
  const lo = L['lowest-loss-european']?.detail;
  if (lo) document.getElementById('f2-title').textContent = `The band network has the lowest loss at ${lo.better} of ${lo.n} costs`;
  let opt = 'european', meas = 'loss';
  const paperBox = document.getElementById('f2-paper');
  const o = seg('f2-opt', (v) => { opt = v; draw(); });
  const m = seg('f2-meas', (v) => { meas = v; draw(); });
  paperBox.addEventListener('change', () => draw());
  let tableDone = false;
  function draw() {
    const el = document.getElementById('chart-fig2');
    const rows = R.summary.filter((r) => r.option === opt && r.cost > 0);
    const p0 = summaryRow(opt, 'whalley_wilmott', 0).price;
    const paperTab = opt === 'european' ? (meas === 'loss' ? R.paper.B1 : R.paper.B2) : (meas === 'loss' ? null : R.paper.B4);
    const paperP0 = paperTab && meas === 'spread' ? paperTab.find((r) => r.cost === 0).whalley_wilmott : null;
    const val = (r) => (meas === 'loss' ? r.loss : r.price - p0);
    const f = frame(el, 360, { top: 16, right: 112, bottom: 38, left: 64 }, `Figure 2 replication, ${opt}, ${meas}`);
    const x = d3.scaleLog().domain([3.5e-5, 8.5e-3]).range([0, f.w]);
    const all = rows.map(val).concat(meas === 'loss' ? rows.map((r) => r.loss + r.loss_sd) : []);
    if (paperTab && paperBox.checked) for (const r of paperTab) if (r.cost > 0) for (const k of ['band', 'feedforward', 'whalley_wilmott']) all.push(meas === 'loss' ? r[k] : r[k] - paperP0);
    const y = meas === 'loss' ? d3.scaleLinear().domain(d3.extent(all)).nice().range([f.h, 0]) : d3.scaleLog().domain([d3.min(all.filter((v) => v > 0)) * 0.8, d3.max(all) * 1.25]).range([f.h, 0]);
    const yt = meas === 'loss' ? y.ticks(5) : logTicks(...y.domain());
    f.g.append('g').attr('class', 'grid').call(d3.axisLeft(y).tickValues(yt).tickSize(-f.w).tickFormat(''));
    f.g.append('g').attr('class', 'axis').call(d3.axisLeft(y).tickValues(yt).tickFormat(meas === 'loss' ? d3.format('.4f') : (d) => fmtSci(d, 0).replace(/^1×/, '')).tickSizeOuter(0)).select('.domain').remove();
    f.g.append('text').attr('class', 'axis-label').attr('x', 0).attr('y', -2).attr('dy', '-0.2em').text(meas === 'loss' ? 'loss E[exp(−P)], lower is better' : 'price spread p(c) − p(0), log');
    logXAxis(f, x, 'cost rate c (log)');
    for (const method of ['whalley_wilmott', 'feedforward', 'band']) {
      const rs = rows.filter((r) => r.method === method);
      const pts = rs.map((r) => ({ c: r.cost, v: val(r), sd: meas === 'loss' ? r.loss_sd : r.price_sd })).filter((p) => p.v > 0 || meas === 'loss');
      f.g.append('path').datum(pts).attr('fill', 'none').attr('stroke', COL[method]).attr('stroke-width', method === 'band' ? 2.25 : 1.5).attr('d', d3.line().x((p) => x(p.c)).y((p) => y(p.v)));
      f.g.selectAll(null).data(pts).join('line').attr('x1', (p) => x(p.c)).attr('x2', (p) => x(p.c))
        .attr('y1', (p) => y(Math.max(p.v - p.sd, meas === 'loss' ? -Infinity : p.v * 0.5))).attr('y2', (p) => y(p.v + p.sd)).attr('stroke', COL[method]).attr('stroke-width', 1);
      f.g.selectAll(null).data(pts).join('path').attr('transform', (p) => `translate(${x(p.c)},${y(p.v)})`).attr('d', d3.symbol(SHAPE[method], 30)).attr('fill', COL[method]);
      const last = pts[pts.length - 1];
      if (last) f.g.append('text').attr('class', 'dlabel').attr('x', f.w + 8).attr('y', y(last.v)).attr('dy', '0.35em').attr('fill', COL[method]).text(LABEL[method]);
      if (paperTab && paperBox.checked) {
        const pp = paperTab.filter((r) => r.cost > 0).map((r) => ({ c: r.cost, v: meas === 'loss' ? r[method] : r[method] - paperP0 })).filter((p) => p.v > 0 || meas === 'loss');
        f.g.selectAll(null).data(pp).join('path').attr('transform', (p) => `translate(${x(p.c)},${y(p.v)})`).attr('d', d3.symbol(SHAPE[method], 46)).attr('fill', 'none').attr('stroke', COL[method]).attr('stroke-width', 1.1).attr('opacity', 0.9);
      }
    }
    // dodge overlapping direct labels
    const labs = f.g.selectAll('text.dlabel').nodes().sort((a, b) => +a.getAttribute('y') - +b.getAttribute('y'));
    for (let i = 1; i < labs.length; i++) { const p = +labs[i - 1].getAttribute('y'), c = +labs[i].getAttribute('y'); if (c - p < 14) labs[i].setAttribute('y', p + 14); }
    if (meas === 'spread') {
      const sl = R.slopes.filter((s) => s.option === opt).map((s) => `${LABEL[s.method]} ${s.exponent != null ? s.exponent.toFixed(2) : 'n/a'}`).join(' · ');
      document.getElementById('f2-readout').innerHTML = `Fitted exponent of p(c) − p(0) for c ≤ e⁻⁷ (theory 2/3): <b>${esc(sl)}</b>. p(0) = ${f6(p0)} (ours), ${paperP0 != null ? f6(paperP0) : 'n/a'} (paper).`;
    } else {
      const d = L[`lowest-loss-${opt}`]?.detail;
      document.getElementById('f2-readout').innerHTML = d ? `Band network lower than feed-forward at <b>${d.better}/${d.n}</b> costs, clearly lower (beyond 2 standard errors) at <b>${d.clearly_better}</b>, clearly higher at <b>${d.clearly_worse}</b>.${opt === 'lookback' ? ' The paper has no lookback loss table (its Table B3 is a copy of B1).' : ''}` : '';
    }
    // hover
    const costsPos = [...new Set(rows.map((r) => r.cost))];
    const rule = f.g.append('line').attr('y1', 0).attr('y2', f.h).attr('stroke', tv('--ink')).attr('opacity', 0);
    f.svg.on('mousemove', (ev) => {
      const [px] = d3.pointer(ev, f.g.node()); if (px < 0 || px > f.w) return hideTip();
      const c = costsPos.reduce((a, b) => (Math.abs(Math.log(b) - Math.log(x.invert(px))) < Math.abs(Math.log(a) - Math.log(x.invert(px))) ? b : a));
      rule.attr('x1', x(c)).attr('x2', x(c)).attr('opacity', 0.3);
      const lines = ['band', 'feedforward', 'whalley_wilmott'].map((mm) => { const r = rows.find((q) => q.method === mm && q.cost === c); return `${LABEL[mm].padEnd(16)} ${f6(val(r))}`; });
      showTip(`c = ${fmtSci(c)}<br>${lines.join('<br>').replace(/ /g, '&nbsp;')}`, ev);
    }).on('mouseleave', () => { hideTip(); rule.attr('opacity', 0); });
    if (!tableDone) {
      tableDone = true;
      dataTable(el.parentElement, 'Data table (European and lookback, all methods)', [
        { h: 'option', f: (r) => r.option }, { h: 'method', f: (r) => LABEL[r.method] }, { h: 'c', f: (r) => fmtSci(r.cost), n: 1 },
        { h: 'loss', f: (r) => r.loss.toFixed(6), n: 1 }, { h: 'loss sd', f: (r) => r.loss_sd.toExponential(1), n: 1 }, { h: 'price', f: (r) => r.price.toFixed(6), n: 1 }], R.summary);
    }
  }
  chart('chart-fig2', draw, draw);
}

// ---------------------------------------------------------------- 04 training curves (V8)

function fig4Chart() {
  const H = D.histories;
  const el = document.getElementById('chart-fig4');
  let opt = 'european', ci = '11', lr = '0.001';
  const seedsBox = document.getElementById('f4-seeds');
  const lrSeg = document.getElementById('f4-lr');
  seg('f4-opt', (v) => { opt = v; if (opt === 'lookback') { lr = '0.001'; lrSeg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === '0.001'))); } draw(); });
  seg('f4-cost', (v) => { ci = v; draw(); });
  seg('f4-lr', (v) => { lr = v; draw(); });
  seedsBox.addEventListener('change', () => draw());
  const conv = Object.fromEntries((R.convergence || []).map((c) => [`${c.option}|${c.cost_index}`, c]));
  if (conv['european|11']) document.getElementById('f4-title').textContent = `The band network converges in ${conv['european|11'].band} iterations, feed-forward in ${conv['european|11'].feedforward}`;
  const dec = (a) => a.map((v) => 1 + v / H.scale);
  const roll = (a, w = 20) => a.map((_, i) => (i + 1 < w ? NaN : d3.mean(a.slice(i + 1 - w, i + 1))));
  function draw() {
    if (!H || H.status !== 'ready') { el.innerHTML = pendingPanel('training histories', 'Kaggle session 1'); return; }
    lrSeg.querySelectorAll('button').forEach((b) => { b.disabled = opt === 'lookback' && b.dataset.v !== '0.001'; });
    const lrKey = lr === '0.001' ? '0.001' : lr;
    const curves = {};
    for (const m of ['band', 'feedforward']) { const k = `${opt}|${m}|${ci}|${lrKey}`; if (H.mean[k]) curves[m] = dec(H.mean[k]); }
    if (!curves.band) { el.innerHTML = pendingPanel('this setting', 'a run that does not exist (other learning rates exist for the European option only)'); return; }
    const rolled = Object.fromEntries(Object.entries(curves).map(([k, v]) => [k, roll(v)]));
    // the pre-registered rule, recomputed here (same as make_report.convergence)
    const target = Math.min(...Object.values(curves).map((c) => d3.mean(c.slice(-50)))) + (R.rules?.converged ?? 1e-4);
    const hit = Object.fromEntries(Object.entries(rolled).map(([k, v]) => { const i = v.findIndex((q) => q <= target); return [k, i < 0 ? null : i + 1]; }));
    const f = frame(el, 340, { top: 14, right: 104, bottom: 38, left: 64 }, 'Training loss against iteration');
    const n = curves.band.length;
    const x = d3.scaleLinear().domain([0, n]).range([0, f.w]);
    const vals = Object.values(rolled).flat().filter(isFinite);
    const y = d3.scaleLinear().domain([d3.min(vals) - 0.0002, d3.quantile(vals.slice().sort(d3.ascending), 0.995) + 0.0002]).nice().range([f.h, 0]);
    axes(f, x, y, { yFmt: d3.format('.4f'), xLabel: 'training iteration', yLabel: 'loss E[exp(−P)], 20-iteration mean' });
    f.g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(target)).attr('y2', y(target)).attr('stroke', tv('--nohedge')).attr('stroke-dasharray', '3 3');
    f.g.append('text').attr('class', 'note').attr('x', 4).attr('y', y(target) - 4).text('better final loss + 10⁻⁴');
    if (seedsBox.checked && H.seeds) {
      for (const m of ['feedforward', 'band']) {
        const s = H.seeds[`${opt}|${m}|${ci}|${lrKey}`];
        if (!s) continue;
        for (const arr of Object.values(s)) f.g.append('path').datum(roll(dec(arr))).attr('fill', 'none').attr('stroke', COL[m]).attr('stroke-opacity', 0.25).attr('stroke-width', 1).attr('d', d3.line().defined(isFinite).x((_, i) => x(i)).y((v) => y(Math.min(Math.max(v, y.domain()[0]), y.domain()[1]))));
      }
    }
    for (const m of ['feedforward', 'band']) {
      if (!rolled[m]) continue;
      f.g.append('path').datum(rolled[m]).attr('fill', 'none').attr('stroke', COL[m]).attr('stroke-width', m === 'band' ? 2.25 : 1.75).attr('d', d3.line().defined(isFinite).x((_, i) => x(i)).y((v) => y(Math.min(Math.max(v, y.domain()[0]), y.domain()[1]))));
      const lastV = rolled[m][n - 1];
      f.g.append('text').attr('class', 'dlabel').attr('x', f.w + 8).attr('y', y(Math.min(Math.max(lastV, y.domain()[0]), y.domain()[1]))).attr('dy', '0.35em').attr('fill', COL[m]).text(LABEL[m]);
      if (hit[m]) {
        f.g.append('line').attr('x1', x(hit[m])).attr('x2', x(hit[m])).attr('y1', y(target)).attr('y2', f.h).attr('stroke', COL[m]).attr('stroke-dasharray', '2 2');
        f.g.append('text').attr('class', 'dlabel').attr('x', x(hit[m]) + 4).attr('y', f.h - 6).attr('fill', COL[m]).text(hit[m]);
      }
    }
    const labs = f.g.selectAll('text.dlabel').filter(function () { return +this.getAttribute('x') > f.w; }).nodes();
    if (labs.length === 2 && Math.abs(+labs[0].getAttribute('y') - +labs[1].getAttribute('y')) < 14) labs[1].setAttribute('y', +labs[0].getAttribute('y') + (+labs[1].getAttribute('y') >= +labs[0].getAttribute('y') ? 14 : -14));
    const fromLedger = lrKey === '0.001' ? conv[`${opt}|${ci}`] : null;
    const show = (v) => (v == null ? `not within ${n}` : v);
    document.getElementById('f4-readout').innerHTML = `Iterations to converge: band network <b>${show(hit.band)}</b>, feed-forward <b>${show(hit.feedforward)}</b>${fromLedger ? ` (the report: ${show(fromLedger.band)} and ${show(fromLedger.feedforward)})` : ' (seed 0 only; computed here with the same rule)'}.`;
  }
  chart('chart-fig4', draw, draw);
}

// ---------------------------------------------------------------- 04 table cells (V9)

function cellsChart() {
  const el = document.getElementById('chart-cells');
  if (!READY) { el.innerHTML = pendingPanel('replication results', 'Kaggle session 1'); return; }
  let tab = 'B2';
  seg('cells-tab', (v) => { tab = v; draw(); });
  function draw() {
    const cells = R.cells.filter((c) => c.table === tab);
    const cs = [...new Set(cells.map((c) => c.cost))].sort(d3.ascending);
    const methods = ['band', 'feedforward', 'whalley_wilmott'];
    el.innerHTML = '';
    const width = el.clientWidth || 640;
    const rowH = 112;
    const f = frame(el, rowH * 3 + 40, { top: 8, right: 16, bottom: 34, left: 124 }, `Table ${tab}: ours minus paper per cell`);
    const x = d3.scalePoint().domain(cs).range([0, f.w]).padding(0.5);
    const maxAbs = d3.max(cells, (c) => Math.max(Math.abs(c.diff), c.err2)) * 1e6 * 1.08;
    methods.forEach((m, k) => {
      const g = f.g.append('g').attr('transform', `translate(0,${k * rowH})`);
      const y = d3.scaleLinear().domain([-maxAbs, maxAbs]).range([rowH - 18, 6]);
      g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(0)).attr('y2', y(0)).attr('stroke', tv('--hairline-strong'));
      const cm = cells.filter((c) => c.method === m);
      g.selectAll(null).data(cm).join('rect').attr('x', (c) => x(c.cost) - 4).attr('width', 8).attr('y', (c) => y(c.err2 * 1e6)).attr('height', (c) => y(-c.err2 * 1e6) - y(c.err2 * 1e6)).attr('fill', tv('--hairline'));
      g.selectAll(null).data(cm).join('circle').attr('cx', (c) => x(c.cost)).attr('cy', (c) => y(c.diff * 1e6)).attr('r', 3.6)
        .attr('fill', (c) => (c.within ? COL[m] : tv('--canvas'))).attr('stroke', COL[m]).attr('stroke-width', 1.4)
        .on('mousemove', (ev, c) => showTip(`${LABEL[m]} · c = ${fmtSci(c.cost)}<br>ours&nbsp;&nbsp;${f6(c.ours)}<br>paper&nbsp;${f6(c.paper)}<br>diff&nbsp;&nbsp;${signed(c.diff)}<br>±2SE&nbsp;&nbsp;${c.err2.toFixed(6)}<br>${c.within ? 'inside' : 'outside'}`, ev)).on('mouseleave', hideTip);
      const w = cm.filter((c) => c.within).length;
      g.append('text').attr('class', 'dlabel').attr('x', -12).attr('y', y(0) - 6).attr('text-anchor', 'end').attr('fill', COL[m]).text(LABEL[m]);
      g.append('text').attr('class', 'note').attr('x', -12).attr('y', y(0) + 10).attr('text-anchor', 'end').text(`${w}/${cm.length} inside`);
      g.append('g').attr('class', 'axis').call(d3.axisLeft(y).ticks(3).tickSize(3).tickFormat((d) => (d === 0 ? '0' : d3.format('+')(Math.round(d))))).attr('transform', 'translate(-2,0)').select('.domain').remove();
    });
    f.g.append('g').attr('class', 'axis').attr('transform', `translate(0,${rowH * 3 - 10})`).call(d3.axisBottom(x).tickFormat((d, i) => (i % 3 === 0 ? fmtSci(d) : '')).tickSizeOuter(0));
    f.g.append('text').attr('class', 'axis-label').attr('x', f.w).attr('y', rowH * 3 + 24).attr('text-anchor', 'end').text('cost rate c (one column per table row) · y: ours − paper, ×10⁻⁶');
    const within = cells.filter((c) => c.within).length;
    const rule = L[`match-${tab}`];
    document.getElementById('cells-readout').innerHTML = `<b>${within}/${cells.length}</b> cells inside ±2 standard errors${rule ? ` · verdict ${tag(rule.verdict)}` : ' · Table B4 is shown for completeness and is not part of the rule'}.`;
    const pos = cells.filter((c) => c.cost > 0), below = pos.filter((c) => c.diff < 0).length;
    const zero = cells.filter((c) => c.cost === 0);
    document.getElementById('cells-reading').innerHTML = `At zero cost, ${zero.filter((c) => c.within).length} of ${zero.length} methods agree with the paper within error. At positive costs, <b>${below} of ${pos.length}</b> of our values sit below the paper's (lower loss, cheaper price), and the gap grows with cost; the ranking of the methods matches. For the Whalley–Wilmott column the cause is traced (chapter 05: a narrower band). For the networks, the size and sign match the drift in the authors' public code, which our run copies; a drift-free rerun (optional Kaggle session 3) will test it. The rule is strict by design: it compares against standard errors over five seeds, so a steady offset of a few 10⁻⁵ fails it even when every conclusion holds.`;
  }
  chart('chart-cells', draw, draw);
}

// ---------------------------------------------------------------- 05 findings (V10, V11)

function truncation() {
  const d = document.getElementById('t-days'), y = document.getElementById('t-dpy'), out = document.getElementById('trunc');
  function draw() {
    const days = +d.value, dpy = +y.value;
    document.getElementById('t-days-o').textContent = days;
    const q = (days / dpy) / (1 / dpy);
    const pts = Math.trunc(q);
    out.innerHTML = `<span class="c">// the authors' code: n_points = int((T) / (dt))</span>\n(${days}/${dpy}) / (1/${dpy}) = <span class="v">${q.toPrecision(17)}</span>\nint(...)              = <span class="v">${pts}</span> time points  →  <span class="v">${pts - 1}</span> hedging steps  <span class="c">(stated: ${days})</span>`;
  }
  d.addEventListener('input', draw); y.addEventListener('change', draw); draw();
}

function driftChart() {
  const el = document.getElementById('chart-drift');
  const rows = F.drift || [];
  function draw() {
    if (!rows.length) { el.innerHTML = pendingPanel('docs/08 §6.1 table', 'the findings export'); return; }
    const f = frame(el, 150, { top: 10, right: 20, bottom: 34, left: 20 }, 'No-hedge price: paper against drift-free and notebook simulations');
    const paper = rows[0];
    const vals = rows.map((r) => r.price).concat([paper.price - paper.sd, paper.price + paper.sd]);
    const x = d3.scaleLinear().domain(d3.extent(vals)).nice().range([0, f.w]);
    f.g.append('g').attr('class', 'axis').attr('transform', `translate(0,${f.h})`).call(d3.axisBottom(x).ticks(5).tickFormat(d3.format('.5f')).tickSizeOuter(0));
    f.g.append('rect').attr('x', x(paper.price - paper.sd)).attr('width', x(paper.price + paper.sd) - x(paper.price - paper.sd)).attr('y', 0).attr('height', f.h).attr('fill', tv('--hairline'));
    const yy = [f.h * 0.22, f.h * 0.5, f.h * 0.78];
    rows.forEach((r, i) => {
      f.g.append('circle').attr('cx', x(r.price)).attr('cy', yy[i]).attr('r', 5).attr('fill', i === 0 ? tv('--ink') : i === 1 ? COL.band : tv('--canvas')).attr('stroke', i === 2 ? tv('--ink') : 'none');
      const right = x(r.price) < f.w * 0.6;
      f.g.append('text').attr('class', 'dlabel').attr('x', x(r.price) + (right ? 10 : -10)).attr('y', yy[i]).attr('dy', '0.35em').attr('text-anchor', right ? 'start' : 'end').attr('fill', tv('--ink')).text(`${r.simulation.replace(' (mean ± sd over 5 seeds)', ' ± sd')}: ${r.price.toFixed(6)}`);
    });
    f.g.append('text').attr('class', 'axis-label').attr('x', f.w).attr('y', f.h + 30).attr('text-anchor', 'end').text('price of not hedging, European, λ = 1');
  }
  chart('chart-drift', draw, draw);
  const run = document.getElementById('driftfree-run'), dr = F.driftfree_run;
  if (run && dr?.status === 'ready' && dr.runs.length === 2) {
    const [withDrift, free] = dr.runs;
    run.innerHTML = `A full rerun of the grid without the drift supports this: <span class="num">${free.within} of ${free.n}</span> of Table B2's prices fall within two standard errors of the paper, against <span class="num">${withDrift.within} of ${withDrift.n}</span> with the drift, and the band network's no-hedge level moves from <span class="num">${f6(withDrift.level)}</span> to <span class="num">${f6(free.level)}</span>, towards the paper's 0.022675.`;
  } else if (run) {
    run.innerHTML = '<span class="tag pending">pending</span> A full rerun without the drift (Kaggle session 3) tests this.';
  }
}

function wwGapChart() {
  const el = document.getElementById('chart-wwgap');
  const rows = F.ww_width || [], other = F.ww_other_factors || [];
  function draw() {
    if (!rows.length) { el.innerHTML = pendingPanel('docs/08 §6.2 table', 'the findings export'); return; }
    const f = frame(el, 300, { top: 14, right: 150, bottom: 38, left: 52 }, 'Whalley–Wilmott gap to Table B1 by band width');
    const cs = rows.map((r) => r.cost);
    const x = d3.scalePoint().domain(cs).range([0, f.w]).padding(0.5);
    const all = rows.flatMap((r) => [r.drift_eq20, r.driftfree_eq20, r.driftfree_0874, r.paper_sd, -r.paper_sd]).concat(other.map((o) => o.gap));
    const y = d3.scaleLinear().domain(d3.extent(all)).nice().range([f.h, 0]);
    axes(f, x, y, { xFmt: (d) => fmtSci(d), yLabel: 'ours − paper (×10⁻⁶)', xLabel: 'cost rate c' });
    rows.forEach((r) => f.g.append('rect').attr('x', x(r.cost) - 18).attr('width', 36).attr('y', y(r.paper_sd)).attr('height', y(-r.paper_sd) - y(r.paper_sd)).attr('fill', tv('--hairline')));
    f.g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(0)).attr('y2', y(0)).attr('stroke', tv('--nohedge'));
    const series = [
      { k: 'drift_eq20', label: 'Notebook drift, Eq. 20', fill: tv('--canvas'), stroke: tv('--nohedge') },
      { k: 'driftfree_eq20', label: 'Drift-free, Eq. 20', fill: tv('--nohedge'), stroke: tv('--nohedge') },
      { k: 'driftfree_0874', label: 'Drift-free, band × 0.874', fill: tv('--ink'), stroke: tv('--ink') },
    ];
    series.forEach((s) => {
      const pts = rows.map((r) => ({ c: r.cost, v: r[s.k] }));
      f.g.append('path').datum(pts).attr('fill', 'none').attr('stroke', s.stroke).attr('stroke-width', s.k === 'driftfree_0874' ? 2 : 1.2).attr('d', d3.line().x((p) => x(p.c)).y((p) => y(p.v)));
      f.g.selectAll(null).data(pts).join('circle').attr('cx', (p) => x(p.c)).attr('cy', (p) => y(p.v)).attr('r', 4).attr('fill', s.fill).attr('stroke', s.stroke).attr('stroke-width', 1.4)
        .on('mousemove', (ev, p) => showTip(`${s.label}<br>c = ${fmtSci(p.c)}: ${p.v > 0 ? '+' : ''}${p.v}`, ev)).on('mouseleave', hideTip);
      const last = pts[pts.length - 1];
      f.g.append('text').attr('class', 'dlabel').attr('x', f.w + 8).attr('y', y(last.v)).attr('dy', '0.35em').attr('fill', s.stroke).text(s.label);
    });
    const near = (c) => cs.reduce((a, b) => (Math.abs(b - c) < Math.abs(a - c) ? b : a));
    other.forEach((o) => {
      f.g.append('path').attr('transform', `translate(${x(near(o.cost)) + 12},${y(o.gap)})`).attr('d', d3.symbol(d3.symbolDiamond, 34)).attr('fill', 'none').attr('stroke', tv('--muted'))
        .on('mousemove', (ev) => showTip(`band × ${o.factor} (drift-free)<br>c = ${fmtSci(o.cost)}: ${o.gap > 0 ? '+' : ''}${o.gap}`, ev)).on('mouseleave', hideTip);
    });
    f.g.append('text').attr('class', 'note').attr('x', f.w + 8).attr('y', f.h - 4).text('◇ band × 0.75 and × 1.26');
    const labs = f.g.selectAll('text.dlabel').nodes().sort((a, b) => +a.getAttribute('y') - +b.getAttribute('y'));
    for (let i = 1; i < labs.length; i++) { const p = +labs[i - 1].getAttribute('y'), c = +labs[i].getAttribute('y'); if (c - p < 14) labs[i].setAttribute('y', p + 14); }
  }
  chart('chart-wwgap', draw, draw);
}

function lookbackChart() {
  const el = document.getElementById('chart-lookback');
  const rows = F.lookback_continuous || [];
  function draw() {
    if (!rows.length) { el.innerHTML = pendingPanel('docs/08 §6.3 table', 'the findings export'); return; }
    const f = frame(el, 260, { top: 14, right: 150, bottom: 38, left: 64 }, 'Lookback Whalley–Wilmott price: paper Table B4 against ours');
    const x = d3.scalePoint().domain(rows.map((r) => r.cost)).range([0, f.w]).padding(0.5);
    const lbRows = N.lookback_benchmark?.status === 'ready' ? N.lookback_benchmark.rows.filter((q) => q.monitoring === 'daily' && rows.some((r) => Math.abs(q.cost - r.cost) < 6e-7)).map((q) => q.price) : [];
    const y = d3.scaleLinear().domain(d3.extent(rows.flatMap((r) => [r.paper, r.ours]).concat(lbRows))).nice().range([f.h, 0]);
    axes(f, x, y, { xFmt: (d) => fmtSci(d), yFmt: d3.format('.4f'), xLabel: 'cost rate c', yLabel: 'price' });
    const nohedge = summaryRow('lookback', 'band', 21);
    if (nohedge) {
      f.g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(nohedge.price)).attr('y2', y(nohedge.price)).attr('stroke', tv('--nohedge')).attr('stroke-dasharray', '3 3');
      f.g.append('text').attr('class', 'note').attr('x', 4).attr('y', y(nohedge.price) - 5).text(`no-hedge level (band network at top cost) ${f6(nohedge.price)}`);
    }
    for (const [k, col, lab] of [['paper', tv('--nohedge'), 'Paper, Table B4'], ['ours', COL.whalley_wilmott, 'Ours, continuous greeks']]) {
      f.g.append('path').datum(rows).attr('fill', 'none').attr('stroke', col).attr('stroke-width', 2).attr('d', d3.line().x((r) => x(r.cost)).y((r) => y(r[k])));
      f.g.selectAll(null).data(rows).join('path').attr('transform', (r) => `translate(${x(r.cost)},${y(r[k])})`).attr('d', d3.symbol(d3.symbolTriangle, 36)).attr('fill', k === 'ours' ? col : tv('--canvas')).attr('stroke', col);
      f.g.append('text').attr('class', 'dlabel').attr('x', f.w + 8).attr('y', y(rows[rows.length - 1][k])).attr('dy', '0.35em').attr('fill', k === 'ours' ? col : tv('--muted')).text(lab);
    }
    const lb = N.lookback_benchmark;
    if (lb?.status === 'ready') {
      const daily = rows.map((r) => { const v = lb.rows.filter((q) => q.monitoring === 'daily' && Math.abs(q.cost - r.cost) < 6e-7).map((q) => q.price); return { cost: r.cost, v: v.length ? d3.mean(v) : NaN }; }).filter((r) => isFinite(r.v));
      if (daily.length) {
        const col = tv('--ink');
        f.g.append('path').datum(daily).attr('fill', 'none').attr('stroke', col).attr('stroke-width', 1.5).attr('stroke-dasharray', '5 3').attr('d', d3.line().x((r) => x(r.cost)).y((r) => y(r.v)));
        f.g.selectAll(null).data(daily).join('circle').attr('cx', (r) => x(r.cost)).attr('cy', (r) => y(r.v)).attr('r', 3).attr('fill', col);
        f.g.append('text').attr('class', 'dlabel').attr('x', f.w + 8).attr('y', y(daily[daily.length - 1].v) + 14).attr('dy', '0.35em').attr('fill', col).text('Ours, daily greeks');
      }
    }
    document.getElementById('lookback-s2').innerHTML = lb?.status === 'ready'
      ? '<p class="small" style="margin-top:8px">Dashed: the same benchmark with greeks corrected for daily monitoring (Broadie–Glasserman–Kou), mean over seeds. Full table: <code>results/lookback_benchmark/lookback_ww_monitoring.md</code>.</p>'
      : '<p class="small" style="margin-top:8px"><span class="tag pending">pending</span> The same benchmark with daily-monitoring greeks (Broadie–Glasserman–Kou correction) runs in Kaggle session 2.</p>';
  }
  chart('chart-lookback', draw, draw);
}

// ---------------------------------------------------------------- 06 Hedging Lab (V12)

let worker = null;
function makeWorker() {
  try {
    const blob = new Blob([__WORKER_SRC__], { type: 'text/javascript' });
    const w = new Worker(URL.createObjectURL(blob));
    return w;
  } catch (e) { return null; }
}

function labSection() {
  const optSeg = seg('lab-opt', () => run());
  const cost = document.getElementById('lab-cost'), seed = document.getElementById('lab-seed'), nSel = document.getElementById('lab-n');
  const status = document.getElementById('lab-status'), pathS = document.getElementById('lab-path');
  let simSeed = 2021, last = null, reqId = 0, pending = new Map();
  const methods = ['band', 'feedforward', 'whalley_wilmott', 'delta', 'no_hedge'];
  worker = makeWorker();
  if (worker) {
    worker.onmessage = (ev) => { const cb = pending.get(ev.data.id); if (cb) { pending.delete(ev.data.id); cb(ev.data); } };
    worker.onerror = () => { worker = null; };
  }
  const compute = (msg) => new Promise((resolve) => {
    const id = ++reqId; msg.id = id;
    if (worker) { pending.set(id, resolve); worker.postMessage(msg); }
    else setTimeout(() => { const t0 = performance.now(); try { resolve({ ok: true, out: runLab(msg), ms: performance.now() - t0, id }); } catch (e) { resolve({ ok: false, error: String(e), id }); } }, 30);
  });
  async function run() {
    const option = optSeg.value || 'european', ci = +cost.value, s = +seed.value, n = +nSel.value;
    document.getElementById('lab-cost-o').textContent = fmtSci(costs[ci]);
    document.getElementById('lab-seed-o').textContent = s;
    status.className = 'status busy'; status.textContent = 'Simulating and hedging…';
    let band, ff;
    try { [band, ff] = await Promise.all([getModel('band', option, ci, s), getModel('feedforward', option, ci, s)]); } catch (e) { status.className = 'status'; status.textContent = 'Model weights missing: run scripts/export_dashboard.py.'; return; }
    const res = await compute({ option, cost: costs[ci], n, simSeed, models: { band: { shapes: band.shapes, b64: band.b64 }, feedforward: { shapes: ff.shapes, b64: ff.b64 } } });
    if (res.id !== reqId) return;
    if (!res.ok) { status.className = 'status'; status.textContent = `Error: ${res.error}`; return; }
    last = { ...res.out, option, ci, n };
    status.className = 'status'; status.textContent = `${int(n)} paths × 5 hedgers in ${Math.round(res.ms)} ms${worker ? ' (background worker)' : ''}`;
    pathS.max = n - 1; if (+pathS.value > n - 1) pathS.value = 0;
    drawPath(); drawDist(); drawTable();
  }
  function drawPath() {
    if (!last) return;
    const p = +pathS.value, n = last.nSteps, w = n + 1;
    document.getElementById('lab-path-o').textContent = `#${p + 1} of ${int(last.n)}`;
    const pr = Array.from(last.prices.subarray(p * w, p * w + w));
    const x = (f) => d3.scaleLinear().domain([0, n]).range([0, f.w]);
    // price
    let f = frame(document.getElementById('lab-price'), 190, { top: 10, right: 12, bottom: 30, left: 46 }, 'Price path');
    let xs = x(f);
    let y = d3.scaleLinear().domain(d3.extent(pr.concat([1, last.option === 'lookback' ? 1.03 : 1]))).nice().range([f.h, 0]);
    axes(f, xs, y, { xLabel: 'day', yTicks: 4 });
    f.g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(last.option === 'lookback' ? 1.03 : 1)).attr('y2', y(last.option === 'lookback' ? 1.03 : 1)).attr('stroke', '#8c8c8c').attr('stroke-dasharray', '3 3');
    f.g.append('path').datum(pr).attr('fill', 'none').attr('stroke', '#f4f4f4').attr('stroke-width', 1.75).attr('d', d3.line().x((_, i) => xs(i)).y((v) => y(v)));
    // holdings
    f = frame(document.getElementById('lab-hold'), 190, { top: 10, right: 12, bottom: 30, left: 46 }, 'Holdings');
    xs = x(f);
    const H = Object.fromEntries(methods.filter((m) => m !== 'no_hedge').map((m) => [m, Array.from(last.results[m].hedge.subarray(p * n, p * n + n))]));
    const lo = Array.from(last.results.band.lower.subarray(p * n, p * n + n)), hi = Array.from(last.results.band.upper.subarray(p * n, p * n + n));
    const ext = d3.extent([...Object.values(H).flat(), ...lo, ...hi, 0]);
    y = d3.scaleLinear().domain([Math.max(ext[0], -1.5), Math.min(ext[1], 2.5)]).nice().range([f.h, 0]);
    axes(f, xs, y, { xLabel: 'day', yTicks: 4 });
    const idx = d3.range(n);
    f.g.append('path').datum(idx).attr('fill', COL.band).attr('fill-opacity', 0.22).attr('d', d3.area().curve(d3.curveStepAfter).x((i) => xs(i)).y0((i) => y(Math.min(lo[i], hi[i]))).y1((i) => y(Math.max(lo[i], hi[i]))));
    for (const m of ['delta', 'whalley_wilmott', 'feedforward', 'band']) {
      const data = [...H[m], H[m][n - 1]];
      f.g.append('path').datum(data).attr('fill', 'none').attr('stroke', m === 'delta' ? '#c6c6c6' : COL[m]).attr('stroke-width', m === 'band' ? 2 : 1.4).attr('d', d3.line().curve(d3.curveStepAfter).x((_, i) => xs(i)).y((v) => y(v)));
    }
    // cumulative cost
    f = frame(document.getElementById('lab-cost-chart'), 190, { top: 10, right: 12, bottom: 30, left: 54 }, 'Cumulative cost');
    xs = x(f);
    const c = costs[last.ci];
    const cum = Object.fromEntries(Object.entries(H).map(([m, h]) => { let prev = 0, t = 0; const a = [0]; for (let i = 0; i < n; i++) { t += c * pr[i] * Math.abs(h[i] - prev); prev = h[i]; a.push(t); } return [m, a]; }));
    y = d3.scaleLinear().domain([0, Math.max(1e-6, d3.max(Object.values(cum).flat()))]).nice().range([f.h, 0]);
    axes(f, xs, y, { xLabel: 'day', yTicks: 4, yFmt: (d) => fmtSci(d, 0) });
    for (const m of ['delta', 'whalley_wilmott', 'feedforward', 'band']) {
      f.g.append('path').datum(cum[m]).attr('fill', 'none').attr('stroke', m === 'delta' ? '#c6c6c6' : COL[m]).attr('stroke-width', m === 'band' ? 2 : 1.4).attr('d', d3.line().x((_, i) => xs(i)).y((v) => y(v)));
      f.g.append('text').attr('class', 'dlabel').attr('x', f.w - 2).attr('y', y(cum[m][n]) - 4).attr('text-anchor', 'end').attr('fill', m === 'delta' ? '#c6c6c6' : COL[m]).text(LABEL[m]);
    }
    const labs = d3.select('#lab-cost-chart').selectAll('text.dlabel').nodes().sort((a, b) => +a.getAttribute('y') - +b.getAttribute('y'));
    for (let i = 1; i < labs.length; i++) { const pp = +labs[i - 1].getAttribute('y'), cc = +labs[i].getAttribute('y'); if (cc - pp < 16) labs[i].setAttribute('y', pp + 16); }
  }
  function drawDist() {
    if (!last) return;
    const f = frame(document.getElementById('lab-dist'), 220, { top: 10, right: 12, bottom: 30, left: 46 }, 'Distribution of final wealth');
    const ms = ['no_hedge', 'delta', 'whalley_wilmott', 'feedforward', 'band'];
    const all = ms.flatMap((m) => Array.from(last.results[m].wealth));
    const lo = d3.quantile(all.slice().sort(d3.ascending), 0.005), hi = d3.quantile(all.slice().sort(d3.ascending), 0.995);
    const x = d3.scaleLinear().domain([lo, Math.max(hi, 0.005)]).nice().range([0, f.w]);
    const bins = d3.bin().domain(x.domain()).thresholds(x.ticks(40));
    const hs = Object.fromEntries(ms.map((m) => [m, bins(Array.from(last.results[m].wealth).filter((v) => v >= x.domain()[0] && v <= x.domain()[1]))]));
    const y = d3.scaleLinear().domain([0, d3.max(Object.values(hs).flat(), (b) => b.length / last.n)]).nice().range([f.h, 0]);
    axes(f, x, y, { xLabel: 'final wealth P (normalised)', yTicks: 3, yFmt: d3.format('.0%'), xTicks: 5 });
    for (const m of ms) {
      const pts = hs[m].flatMap((b) => [[b.x0, b.length / last.n], [b.x1, b.length / last.n]]);
      f.g.append('path').datum(pts).attr('fill', 'none').attr('stroke', m === 'delta' ? '#c6c6c6' : COL[m]).attr('stroke-width', m === 'band' ? 2 : 1.2).attr('d', d3.line().x((p) => x(p[0])).y((p) => y(p[1])));
    }
  }
  function drawTable() {
    if (!last) return;
    const rows = methods.map((m) => {
      const r = last.results[m], w = Array.from(r.wealth), c = Array.from(r.cost);
      const LR = window.NDH.labref;
      const ref = m === 'delta' || m === 'no_hedge' ? LR?.[last.option]?.[m]?.[last.ci]?.rho : summaryRow(last.option, m, last.ci)?.price;
      return { m, rho: r.risk.rho, se: r.risk.se, ref, mean: d3.mean(w), sd: d3.deviation(w), cost: d3.mean(c) };
    });
    // "lowest" only when the gap to the runner-up exceeds 2 standard errors; otherwise it is noise.
    const sorted = rows.slice().sort((a, b) => a.rho - b.rho);
    const clear = last.n >= 200 && sorted[0].rho + 2 * Math.hypot(sorted[0].se, sorted[1].se) < sorted[1].rho;
    const best = clear ? sorted[0].rho : NaN;
    const refBest = d3.least(rows.filter((r) => r.ref != null), (r) => r.ref);
    const neverTrades = rows.find((r) => r.m === 'band').cost === 0 && last.ci > 0;
    document.getElementById('lab-table').innerHTML = `<table class="t"><thead><tr><th>Hedger</th><th class="n">Risk ρ (lower is better)</th><th class="n">± s.e.</th><th class="n">Reference ρ</th><th class="n">Mean P</th><th class="n">Std P</th><th class="n">Mean cost</th></tr></thead><tbody>
      ${rows.map((r) => `<tr><td><span style="display:inline-block;width:10px;height:10px;background:${r.m === 'delta' ? '#c6c6c6' : COL[r.m]};margin-right:8px"></span>${LABEL[r.m]}${r.rho === best ? ' <span class="tag ok">lowest</span>' : ''}</td><td class="n">${f6(r.rho)}</td><td class="n">${last.n >= 200 ? r.se.toFixed(6) : '—'}</td><td class="n">${r.ref != null ? f6(r.ref) : '—'}</td><td class="n">${signed(r.mean)}</td><td class="n">${f6(r.sd)}</td><td class="n">${fmtSci(r.cost, 2)}</td></tr>`).join('')}</tbody></table>${!clear && last.n >= 200 ? `<p class="small" style="margin-top:8px">No hedger is clearly lowest on ${last.n.toLocaleString('en-US')} paths (gaps within two standard errors). On the reference column the lowest is ${refBest ? LABEL[refBest.m] : 'n/a'}.</p>` : ''}${neverTrades ? '<p class="small" style="margin-top:8px">At this cost the band network\'s band contains zero on every path, so it never trades: it has learned the no-hedge strategy, exactly as the paper describes for high costs.</p>' : ''}`;
  }
  [cost, seed].forEach((e) => e.addEventListener('change', run));
  [cost, seed].forEach((e) => e.addEventListener('input', () => { document.getElementById('lab-cost-o').textContent = fmtSci(costs[+cost.value]); document.getElementById('lab-seed-o').textContent = seed.value; }));
  nSel.addEventListener('change', run);
  pathS.addEventListener('input', drawPath);
  document.getElementById('lab-run').addEventListener('click', () => { simSeed += 1; run(); });
  chart('lab-price', run, () => { drawPath(); drawDist(); });
}

// ---------------------------------------------------------------- 07 NIFTY data (V13-V15)

function volChart() {
  const el = document.getElementById('chart-vol');
  const ws = (N.windows || []).map((w) => ({ ...w, d: new Date(w.start) }));
  if (!ws.length) { el.innerHTML = pendingPanel('calibration', 'scripts/calibrate_nifty.py'); return; }
  const calm = ws.filter((w) => w.sigma < 0.2).length;
  document.getElementById('vol-title').textContent = `NIFTY ran calmer than the paper's 20% in ${calm} of ${ws.length} months`;
  const rules = N.rules || {};
  const events = [
    ...(rules.stt_futures_sell || []).slice(1).map((r) => ({ d: new Date(r.from), t: `STT on futures sales → ${r.value}%`, k: 'STT' })),
    ...(rules.nifty_lot_size || []).slice(1).map((r) => ({ d: new Date(r.from), t: `Lot size → ${r.value}`, k: 'lot' })),
    ...(rules.exchange_txn_futures || []).slice(1).map((r) => ({ d: new Date(r.from), t: `NSE transaction charge → ${r.value}%`, k: 'fee' })),
    ...(rules.expiry_weekday || []).slice(1).map((r) => ({ d: new Date(r.from), t: `Monthly expiry → ${r.value}`, k: 'expiry' })),
  ];
  let tableDone = false;
  function draw() {
    const f = frame(el, 330, { top: 14, right: 18, bottom: 58, left: 46 }, 'Realised volatility and India VIX by month, 2010 to 2026');
    const x = d3.scaleTime().domain(d3.extent(ws, (w) => w.d)).range([0, f.w]);
    const y = d3.scaleLinear().domain([0, Math.max(0.5, d3.max(ws, (w) => Math.max(w.sigma, w.vix || 0)))]).nice().range([f.h, 0]);
    const covid = [new Date('2020-02-01'), new Date('2020-06-30')];
    f.g.append('rect').attr('x', x(covid[0])).attr('width', x(covid[1]) - x(covid[0])).attr('y', 0).attr('height', f.h).attr('fill', tv('--surface'));
    f.g.append('text').attr('class', 'note').attr('x', x(covid[1]) + 4).attr('y', 12).text('COVID, Feb–Jun 2020');
    axes(f, x, y, { yFmt: d3.format('.0%'), yLabel: 'annualised volatility', xTicks: 8, xFmt: d3.timeFormat('%Y') });
    f.g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(0.2)).attr('y2', y(0.2)).attr('stroke', COL.band).attr('stroke-dasharray', '5 4').attr('stroke-width', 1.5);
    f.g.append('text').attr('class', 'dlabel').attr('x', f.w).attr('y', y(0.2) - 6).attr('text-anchor', 'end').attr('fill', COL.band).text('paper σ = 20%');
    f.g.append('path').datum(ws.filter((w) => w.vix != null)).attr('fill', 'none').attr('stroke', tv('--nohedge')).attr('stroke-width', 1.2).attr('d', d3.line().x((w) => x(w.d)).y((w) => y(w.vix)));
    f.g.append('path').datum(ws).attr('fill', 'none').attr('stroke', tv('--ink')).attr('stroke-width', 1.75).attr('d', d3.line().x((w) => x(w.d)).y((w) => y(w.sigma)));
    const ev = f.g.append('g').attr('transform', `translate(0,${f.h + 22})`);
    const kinds = { STT: 0, fee: 0, lot: 10, expiry: 10 };
    ev.selectAll(null).data(events).join('path').attr('transform', (e) => `translate(${x(e.d)},${kinds[e.k]})`).attr('d', (e) => d3.symbol(e.k === 'lot' ? d3.symbolSquare : e.k === 'expiry' ? d3.symbolDiamond : d3.symbolTriangle, 28)())
      .attr('fill', (e) => (e.k === 'STT' || e.k === 'fee' ? tv('--ink') : tv('--nohedge')))
      .on('mousemove', (evn, e) => showTip(`${d3.timeFormat('%d %b %Y')(e.d)}<br>${esc(e.t)}`, evn)).on('mouseleave', hideTip);
    ev.append('text').attr('class', 'note').attr('x', -6).attr('y', 4).attr('text-anchor', 'end').text('tax');
    ev.append('text').attr('class', 'note').attr('x', -6).attr('y', 14).attr('text-anchor', 'end').text('lot');
    const rule = f.g.append('line').attr('y1', 0).attr('y2', f.h).attr('stroke', tv('--ink')).attr('opacity', 0);
    const bis = d3.bisector((w) => w.d).center;
    f.svg.on('mousemove', (evn) => {
      const [px, py] = d3.pointer(evn, f.g.node()); if (px < 0 || px > f.w || py > f.h) { rule.attr('opacity', 0); return; }
      const w = ws[bis(ws, x.invert(px))]; rule.attr('x1', x(w.d)).attr('x2', x(w.d)).attr('opacity', 0.25);
      showTip(`${w.start} → ${w.end}<br>realised σ ${(w.sigma * 100).toFixed(1)}%<br>VIX ${w.vix != null ? (w.vix * 100).toFixed(1) + '%' : 'n/a'}<br>c base ${fmtSci(w.c, 2)} · lot ${w.lot_size}<br>NIFTY ${int(Math.round(w.level))}`, evn);
    }).on('mouseleave', () => { hideTip(); rule.attr('opacity', 0); });
    document.getElementById('vol-readout').innerHTML = N.sigma_percentiles ? `Realised σ: 5th percentile <b>${N.sigma_percentiles.p05.toFixed(3)}</b>, median <b>${N.sigma_percentiles.median.toFixed(3)}</b>, 95th <b>${N.sigma_percentiles.p95.toFixed(3)}</b>. India VIX: median <b>${N.vix_median.toFixed(3)}</b>, correlation with realised σ <b>${N.vix_corr.toFixed(2)}</b>.` : '';
    if (!tableDone) { tableDone = true; dataTable(el.parentElement, `Data table (${ws.length} months)`, [{ h: 'start', f: (w) => w.start }, { h: 'σ', f: (w) => w.sigma.toFixed(4), n: 1 }, { h: 'VIX', f: (w) => (w.vix != null ? w.vix.toFixed(4) : ''), n: 1 }, { h: 'c base', f: (w) => w.c.toExponential(3), n: 1 }, { h: 'c stress', f: (w) => w.c_stress.toExponential(3), n: 1 }, { h: 'lot', f: (w) => w.lot_size, n: 1 }], ws); }
  }
  chart('chart-vol', draw, draw);
}

function costChart() {
  const el = document.getElementById('chart-cost');
  const P = N.periods || [];
  let caseV = 'base';
  seg('cost-case', (v) => { caseV = v; draw(); });
  function draw() {
    if (!P.length) { el.innerHTML = pendingPanel('cost periods', 'scripts/calibrate_nifty.py'); return; }
    const parts = [['stt_half', 'STT / 2', tv('--ink')], ['stamp_half', 'stamp duty / 2', tv('--subtle')], ['fees_gst', 'exchange + SEBI fees, with GST', tv('--grey-3')], [caseV === 'base' ? 'half_spread_base' : 'half_spread_stress', caseV === 'base' ? 'half spread: half a tick' : 'half spread: 0.5 points', 'url(#hatch)']];
    const f = frame(el, 74 + P.length * 44, { top: 34, right: 96, bottom: 40, left: 168 }, 'Cost per unit traded by tax period');
    const defs = f.svg.append('defs');
    const pat = defs.append('pattern').attr('id', 'hatch').attr('patternUnits', 'userSpaceOnUse').attr('width', 6).attr('height', 6).attr('patternTransform', 'rotate(45)');
    pat.append('rect').attr('width', 6).attr('height', 6).attr('fill', tv('--canvas')); pat.append('line').attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', 6).attr('stroke', tv('--ink')).attr('stroke-width', 2);
    const tot = (p) => (caseV === 'base' ? p.c_base : p.c_stress);
    const x = d3.scaleLinear().domain([0, d3.max(P, (p) => p.c_stress)]).nice().range([0, f.w]);
    const y = d3.scaleBand().domain(P.map((p) => `${p.from} → ${p.to}`)).range([0, f.h]).padding(0.3);
    f.g.append('g').attr('class', 'grid').attr('transform', `translate(0,${f.h})`).call(d3.axisBottom(x).ticks(5).tickSize(-f.h).tickFormat(''));
    f.g.append('g').attr('class', 'axis').attr('transform', `translate(0,${f.h})`).call(d3.axisBottom(x).ticks(5).tickFormat((d) => (d * 1e5).toFixed(0)).tickSizeOuter(0));
    f.g.append('g').attr('class', 'axis').call(d3.axisLeft(y).tickSize(0)).select('.domain').remove();
    P.forEach((p) => {
      let acc = 0; const yy = y(`${p.from} → ${p.to}`);
      for (const [k, lab, col] of parts) {
        const v = p[k];
        f.g.append('rect').attr('x', x(acc)).attr('width', Math.max(0, x(acc + v) - x(acc))).attr('y', yy).attr('height', y.bandwidth()).attr('fill', col).attr('stroke', col.startsWith('url') ? tv('--ink') : 'none').attr('stroke-width', 0.75)
          .on('mousemove', (ev) => showTip(`${p.from} → ${p.to}<br>${lab}: ${fmtSci(v, 2)}<br>total c: ${fmtSci(tot(p), 2)}<br>median NIFTY ${int(p.median_level)}, tick ${p.tick}`, ev)).on('mouseleave', hideTip);
        acc += v;
      }
      f.g.append('text').attr('class', 'dlabel').attr('x', x(tot(p)) + 6).attr('y', yy + y.bandwidth() / 2).attr('dy', '0.35em').attr('fill', tv('--ink')).text(fmtSci(tot(p), 2));
    });
    const lg = f.g.append('g').attr('transform', 'translate(0,-24)');
    let lx = 0;
    for (const [, lab, col] of parts) { lg.append('rect').attr('x', lx).attr('y', 0).attr('width', 10).attr('height', 10).attr('fill', col).attr('stroke', col.startsWith('url') ? tv('--ink') : 'none'); const t = lg.append('text').attr('class', 'note').attr('x', lx + 14).attr('y', 9).text(lab); lx += 14 + t.node().getComputedTextLength() + 18; }
    f.g.append('text').attr('class', 'axis-label').attr('x', f.w).attr('y', f.h + 34).attr('text-anchor', 'end').text('cost per unit traded, ×10⁻⁵');
  }
  chart('chart-cost', draw, draw);
}

function spreadChart() {
  const el = document.getElementById('chart-spread');
  const ms = (N.monthly_spreads || []).map((m) => ({ ...m, d: new Date(`${m.month}-15`) }));
  function draw() {
    if (!ms.length) { el.innerHTML = pendingPanel('spread evidence', 'scripts/calibrate_nifty.py'); return; }
    const zeros = ms.filter((m) => !(m.abdi_ranaldo_points > 0)).length;
    document.getElementById('spread-title').textContent = `The textbook spread estimators fail on a market this liquid: one returns zero in ${zeros} of ${ms.length} months`;
    const f = frame(el, 300, { top: 14, right: 18, bottom: 34, left: 52 }, 'Monthly spread estimates against one tick');
    const x = d3.scaleTime().domain(d3.extent(ms, (m) => m.d)).range([0, f.w]);
    const pos = ms.flatMap((m) => [m.corwin_schultz_points, m.abdi_ranaldo_points]).filter((v) => v > 0);
    const floor = 0.02;
    const y = d3.scaleLog().domain([floor, d3.max(pos) * 1.3]).range([f.h, 0]).clamp(true);
    axes(f, x, y, { xTicks: 8, xFmt: d3.timeFormat('%Y'), yFmt: (d) => ([0.05, 0.1, 0.5, 1, 5, 10, 50, 100, 500].includes(+d.toPrecision(2)) ? d : ''), yLabel: 'full spread, index points (log)', yTicks: 8 });
    f.g.append('path').datum(ms).attr('fill', 'none').attr('stroke', tv('--ink')).attr('stroke-dasharray', '4 3').attr('stroke-width', 1.5).attr('d', d3.line().curve(d3.curveStepAfter).x((m) => x(m.d)).y((m) => y(m.tick)));
    f.g.append('text').attr('class', 'dlabel').attr('x', f.w).attr('y', y(ms[ms.length - 1].tick) - 6).attr('text-anchor', 'end').attr('fill', tv('--ink')).text('one tick');
    f.g.selectAll(null).data(ms).join('circle').attr('cx', (m) => x(m.d)).attr('cy', (m) => y(m.corwin_schultz_points)).attr('r', 2.4).attr('fill', tv('--ink'));
    f.g.selectAll(null).data(ms).join('circle').attr('cx', (m) => x(m.d)).attr('cy', (m) => (m.abdi_ranaldo_points > 0 ? y(m.abdi_ranaldo_points) : f.h - 3)).attr('r', 2.6).attr('fill', tv('--canvas')).attr('stroke', tv('--subtle'));
    f.g.append('text').attr('class', 'note').attr('x', 4).attr('y', f.h - 8).text('Abdi–Ranaldo = 0');
    const bis = d3.bisector((m) => m.d).center;
    f.svg.on('mousemove', (ev) => { const [px] = d3.pointer(ev, f.g.node()); if (px < 0 || px > f.w) return hideTip(); const m = ms[bis(ms, x.invert(px))]; showTip(`${m.month} · NIFTY ${int(Math.round(m.level))}<br>Corwin–Schultz ${m.corwin_schultz_points.toFixed(1)} pts<br>Abdi–Ranaldo ${m.abdi_ranaldo_points.toFixed(1)} pts<br>one tick ${m.tick}`, ev); }).on('mouseleave', hideTip);
  }
  chart('chart-spread', draw, draw);
}

// ---------------------------------------------------------------- 08 NIFTY results (V16, V17, simulation)

function niftyResults() {
  const body = document.getElementById('nifty-results-body');
  const sim = N.simulation, bt = N.backtest;
  const parts = [];
  if (bt?.status === 'ready' && sim?.status === 'ready') document.getElementById('h-nr').textContent = 'It wins in simulation. On real months it trades less, but is not clearly safer.';
  const METHODS = ['band', 'feedforward', 'whalley_wilmott', 'delta', 'no_hedge'];
  const OPT = { european: 'European call', lookback: 'Lookback call' };

  // ---- A. simulation
  parts.push('<h3>1. Simulated market with NIFTY\'s volatility</h3>');
  if (sim?.status === 'ready') {
    parts.push(`<table class="t" style="max-width:var(--wide)"><thead><tr><th>Option</th><th class="n">Band ≤ feed-forward</th><th class="n">Clearly lower</th><th class="n">Clearly higher</th><th>Verdict</th></tr></thead><tbody>${['european', 'lookback'].map((o) => { const v = sim.verdicts[o]; return `<tr><td>${OPT[o]}</td><td class="n">${v.better}/${v.n}</td><td class="n">${v.clearly_better}</td><td class="n">${v.clearly_worse}</td><td>${tag(v.verdict)}</td></tr>`; }).join('')}</tbody></table>`);
    parts.push(`<div class="figure full"><div class="plot"><p class="fig-title">Price of hedging against the cost rate, NIFTY-calibrated market</p><p class="fig-sub">Mean over 3 seeds; whiskers ± one standard deviation. Vertical marks: NIFTY's real base-case cost in each tax period (chapter 07). Dashed: the zero-cost price.</p><div class="controls"><div class="ctl"><span>Option</span><div class="seg" role="group" id="ns-opt"><button aria-pressed="true" data-v="european">European</button><button aria-pressed="false" data-v="lookback">Lookback</button></div></div></div><div id="chart-nsim"></div><p class="readout" id="nsim-read"></p></div></div>`);
  } else {
    parts.push(pendingPanel('NIFTY-calibrated simulation', 'Kaggle session 2 (SESSION = "nifty")', 'band network loss ≤ feed-forward at ≥ 90% of costs, never worse by more than 2 standard errors.'));
  }

  // ---- B. backtest
  parts.push('<h3>2. Hedging real NIFTY months</h3>');
  if (bt?.status === 'ready') {
    parts.push(`<div class="figure full"><div class="plot"><p class="fig-title">One short option per month, hedged five ways</p><p class="fig-sub">Main case: base spread, realised σ, non-overlapping 21-day months. Rupees per lot at each month's lot size and index level. The verdict column compares the band network with that hedger (95% paired bootstrap interval of the risk difference).</p><div class="controls"><div class="ctl"><span>Option</span><div class="seg" role="group" id="bt-opt"><button aria-pressed="true" data-v="european">European</button><button aria-pressed="false" data-v="lookback">Lookback</button></div></div><div class="ctl"><span>Hedge with</span><div class="seg" role="group" id="bt-hp"><button aria-pressed="true" data-v="spot">Spot index</button><button aria-pressed="false" data-v="futures">Futures</button></div></div></div><div id="bt-table"></div></div></div>`);
    parts.push(`<div class="figure full"><div class="plot"><p class="fig-title">Is the band network less risky? Every comparison, every variant</p><p class="fig-sub">Band network minus the other hedger, risk ρ(P), with 95% bootstrap interval. Left of zero: band network less risky. An interval crossing zero is “no clear difference”.</p><div class="controls"><div class="ctl"><span>Variant</span><select id="bt-var">${Object.keys(bt.variants).map((v) => `<option value="${esc(v)}">${esc({ main: 'main case', stress_spread: 'stress spread (0.5 points)', vix_sigma: 'σ from India VIX', overlapping: 'overlapping months' }[v] || v)}</option>`).join('')}</select></div></div><div id="chart-forest"></div></div></div>`);
    parts.push(`<div class="figure full"><div class="plot"><p class="fig-title">Where the risk sits: by tax period, volatility and COVID</p><p class="fig-sub">Risk ρ(P) of each hedger within each group of months (lower is better). Bold: lowest in the row. Descriptive only: with <span id="bt-nrange"></span> months per group, these are not tests.</p><div id="bt-breaks"></div></div></div>`);
    parts.push('<div class="figure full"><div class="plot"><p class="fig-title">Month by month: band network minus delta hedge</p><p class="fig-sub">Final wealth difference per month, European, spot hedge. Above zero: the band network ended with more. Shaded: COVID, Feb–Jun 2020.</p><div class="controls"><div class="ctl"><span>Units</span><div class="seg" role="group" id="bt-units"><button aria-pressed="true" data-v="P">Normalised</button><button aria-pressed="false" data-v="P_rupees_per_lot">Rupees per lot</button></div></div></div><div id="chart-strip"></div></div></div>');
    parts.push('<h3>3. Reading the result</h3><div class="prose" id="nifty-reading"></div>');
  } else {
    parts.push(pendingPanel('backtest on real NIFTY months', 'Kaggle session 2, then python scripts/backtest_nifty.py', 'the 95% paired bootstrap interval of (band network − benchmark) risk: below zero = clearly less risky; contains zero = no clear difference; above zero = clearly more risky.'));
  }
  body.innerHTML = parts.join('');

  // ---- simulation chart
  if (sim?.status === 'ready') {
    let opt = 'european';
    const draw = () => {
      const el = document.getElementById('chart-nsim');
      const rows = sim.summary.filter((r) => r.option === opt);
      const pos = rows.filter((r) => r.cost > 0);
      const p0 = rows.find((r) => r.method === 'band' && r.cost_index === 0)?.price;
      const f = frame(el, 340, { top: 14, right: 150, bottom: 40, left: 64 }, 'NIFTY-calibrated price against cost');
      const x = d3.scaleLog().domain(d3.extent(pos, (r) => r.cost)).range([0, f.w]);
      const y = d3.scaleLinear().domain(d3.extent(pos.flatMap((r) => [r.price - r.price_sd, r.price + r.price_sd]).concat(p0 ?? []))).nice().range([f.h, 0]);
      f.g.append('g').attr('class', 'grid').call(d3.axisLeft(y).ticks(5).tickSize(-f.w).tickFormat(''));
      f.g.append('g').attr('class', 'axis').call(d3.axisLeft(y).ticks(5).tickFormat(d3.format('.4f'))).select('.domain').remove();
      logXAxis(f, x, 'cost rate c (log)');
      f.g.append('text').attr('class', 'axis-label').attr('x', 0).attr('y', -4).text('price p(c), normalised');
      (N.periods || []).forEach((p, i) => {
        if (p.c_base < x.domain()[0] || p.c_base > x.domain()[1]) return;
        f.g.append('line').attr('x1', x(p.c_base)).attr('x2', x(p.c_base)).attr('y1', 0).attr('y2', f.h).attr('stroke', tv('--hairline-strong')).attr('stroke-dasharray', '2 3');
        f.g.append('text').attr('class', 'note').attr('x', x(p.c_base)).attr('y', 10 + (i % 2) * 12).attr('text-anchor', 'middle').text(`P${i + 1}`)
          .on('mousemove', (ev) => showTip(`Tax period ${i + 1}: ${esc(p.from)} → ${esc(p.to)}<br>real cost c = ${fmtSci(p.c_base, 2)}`, ev)).on('mouseleave', hideTip);
      });
      if (p0 != null) {
        f.g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(p0)).attr('y2', y(p0)).attr('stroke', tv('--muted')).attr('stroke-dasharray', '4 4');
      }
      for (const m of ['whalley_wilmott', 'feedforward', 'band']) {
        const pts = pos.filter((r) => r.method === m).sort((a, b) => a.cost - b.cost);
        f.g.append('path').datum(pts).attr('fill', 'none').attr('stroke', COL[m]).attr('stroke-width', 2).attr('d', d3.line().x((r) => x(r.cost)).y((r) => y(r.price)));
        f.g.selectAll(null).data(pts).join('line').attr('x1', (r) => x(r.cost)).attr('x2', (r) => x(r.cost)).attr('y1', (r) => y(r.price - r.price_sd)).attr('y2', (r) => y(r.price + r.price_sd)).attr('stroke', COL[m]).attr('opacity', 0.6);
        f.g.selectAll(null).data(pts).join('circle').attr('cx', (r) => x(r.cost)).attr('cy', (r) => y(r.price)).attr('r', 3).attr('fill', COL[m])
          .on('mousemove', (ev, r) => showTip(`${LABEL[m]}<br>c = ${fmtSci(r.cost, 2)}<br>price ${f6(r.price)} ± ${f6(r.price_sd)}`, ev)).on('mouseleave', hideTip);
        const last = pts[pts.length - 1];
        f.g.append('text').attr('class', 'dlabel').attr('x', f.w + 8).attr('y', y(last.price)).attr('dy', '0.35em').attr('fill', COL[m]).text(LABEL[m]);
      }
      const labs = f.g.selectAll('text.dlabel').nodes().sort((a, b) => +a.getAttribute('y') - +b.getAttribute('y'));
      for (let i = 1; i < labs.length; i++) { const p = +labs[i - 1].getAttribute('y'), c = +labs[i].getAttribute('y'); if (c - p < 14) labs[i].setAttribute('y', p + 14); }
      const top = (m) => pos.filter((r) => r.method === m).sort((a, b) => b.cost - a.cost)[0];
      const prem = (m) => top(m).price - p0;
      document.getElementById('nsim-read').innerHTML = `Zero-cost price <b>${f6(p0)}</b>. At the highest cost (${fmtSci(top('band').cost)}), hedging costs on top of that: band network <b>${fmtSci(prem('band'), 2)}</b>, feed-forward <b>${fmtSci(prem('feedforward'), 2)}</b>, Whalley–Wilmott <b>${fmtSci(prem('whalley_wilmott'), 2)}</b>. NIFTY's real costs (P1–P5) sit at the low end of the paper's range, where the three are close.`;
    };
    seg('ns-opt', (v) => { opt = v; draw(); });
    chart('chart-nsim', draw, draw);
  }

  if (bt?.status !== 'ready') return;
  const main = bt.variants.main;
  const rs = (v) => `₹${int(Math.round(v))}`;

  // ---- rupee table
  let bOpt = 'european', bHp = 'spot';
  const table = () => {
    const sum = main.summary.filter((r) => r.option === bOpt && r.hedge_price === bHp);
    const comp = main.comparisons.filter((c) => c.option === bOpt && c.hedge_price === bHp);
    const n = sum[0]?.windows;
    document.getElementById('bt-table').innerHTML = `<table class="t"><thead><tr><th>Hedger</th><th class="n">Risk ρ(P)</th><th class="n">Mean P, ₹/lot</th><th class="n">Std P, ₹/lot</th><th class="n">Trading cost, ₹/lot</th><th>Band network against it</th></tr></thead><tbody>${METHODS.map((m) => {
      const r = sum.find((s) => s.method === m); if (!r) return '';
      const c = comp.find((x) => x.versus === m);
      return `<tr><td><span class="swatch" style="display:inline-block;width:10px;height:10px;margin-right:8px;background:${COL[m]}"></span>${LABEL[m]}</td><td class="n">${r.entropic.toFixed(5)}</td><td class="n">${rs(r.mean_rupees)}</td><td class="n">${rs(r.std_rupees)}</td><td class="n">${rs(r.cost_rupees)}</td><td>${c ? `${tag(c.verdict)} <span class="small">${signed(c.difference)} [${signed(c.low)}, ${signed(c.high)}]</span>` : '<span class="small">(itself)</span>'}</td></tr>`;
    }).join('')}</tbody></table><p class="small" style="margin-top:8px">${n} months. P is the dealer's money at expiry after paying the option, hedge gains and costs; it is negative on average because the option premium is not credited (the paper's set-up). ρ(P) = log mean e<sup>−P</sup>, λ = 1.</p>`;
  };
  seg('bt-opt', (v) => { bOpt = v; table(); });
  seg('bt-hp', (v) => { bHp = v; table(); });
  table();

  // ---- forest
  const sel = document.getElementById('bt-var');
  const forest = () => {
    const comp = bt.variants[sel.value].comparisons;
    const narrow = (document.getElementById('chart-forest').clientWidth || 640) < 640;
    const f = narrow
      ? frame(document.getElementById('chart-forest'), 40 + comp.length * 40, { top: 16, right: 12, bottom: 34, left: 12 }, 'Forest plot of risk differences')
      : frame(document.getElementById('chart-forest'), 40 + comp.length * 26, { top: 10, right: 190, bottom: 34, left: 250 }, 'Forest plot of risk differences');
    const x = d3.scaleLinear().domain(d3.extent(comp.flatMap((c) => [c.low, c.high, 0]))).nice().range([0, f.w]);
    const y = d3.scaleBand().domain(comp.map((c, i) => i)).range([0, f.h]).padding(narrow ? 0.1 : 0.35);
    f.g.append('g').attr('class', 'axis').attr('transform', `translate(0,${f.h})`).call(d3.axisBottom(x).ticks(Math.max(3, Math.floor(f.w / 80))).tickFormat(d3.format('+.3f')));
    f.g.append('line').attr('x1', x(0)).attr('x2', x(0)).attr('y1', 0).attr('y2', f.h).attr('stroke', tv('--ink'));
    let prev = '';
    comp.forEach((c, i) => {
      const yy = y(i) + y.bandwidth() / 2, cls = verdictClass(c.verdict), col = cls === 'ok' ? 'var(--ok)' : cls === 'bad' ? 'var(--bad)' : tv('--muted');
      const grp = `${c.option}|${c.hedge_price}`;
      if (grp !== prev && i) f.g.append('line').attr('x1', narrow ? 0 : -240).attr('x2', narrow ? f.w : f.w + 180).attr('y1', y(i) - y.step() * y.paddingInner() / 2 - 2).attr('y2', y(i) - y.step() * y.paddingInner() / 2 - 2).attr('stroke', tv('--hairline'));
      prev = grp;
      f.g.append('line').attr('x1', x(c.low)).attr('x2', x(c.high)).attr('y1', yy).attr('y2', yy).attr('stroke', col).attr('stroke-width', 2);
      f.g.append('circle').attr('cx', x(c.difference)).attr('cy', yy).attr('r', 4).attr('fill', col)
        .on('mousemove', (ev) => showTip(`${OPT[c.option]}, ${c.hedge_price} hedge<br>vs ${LABEL[c.versus]}: ${signed(c.difference)}<br>95% [${signed(c.low)}, ${signed(c.high)}], ${c.windows} months`, ev)).on('mouseleave', hideTip);
      const lab = `${c.option === 'european' ? 'European' : 'Lookback'}, ${c.hedge_price}: vs ${LABEL[c.versus] || c.versus}`;
      if (narrow) {
        f.g.append('text').attr('class', 'note').attr('x', 0).attr('y', yy - 10).text(lab);
        f.g.append('text').attr('class', 'note').attr('x', f.w).attr('y', yy - 10).attr('text-anchor', 'end').attr('fill', col).text(c.verdict.replace('band network ', '').replace('no clear difference', 'no clear diff.'));
      } else {
        f.g.append('text').attr('class', 'note').attr('x', -10).attr('y', yy).attr('dy', '0.35em').attr('text-anchor', 'end').text(lab);
        f.g.append('text').attr('class', 'note').attr('x', f.w + 10).attr('y', yy).attr('dy', '0.35em').attr('fill', col).text(c.verdict);
      }
    });
    f.g.append('text').attr('class', 'axis-label').attr('x', f.w).attr('y', f.h + 30).attr('text-anchor', 'end').text('risk difference, band network − other');
  };
  sel.addEventListener('change', forest); chart('chart-forest', forest, forest);

  // ---- breakdowns
  const breaks = () => {
    const b = bt.breakdowns.filter((r) => r.option === bOpt && r.hedge_price === bHp);
    const groups = [...new Set(b.map((r) => r.group))];
    const ns = b.filter((r) => r.group !== 'all windows').map((r) => r.windows);
    document.getElementById('bt-nrange').textContent = `${d3.min(ns)} to ${d3.max(ns)}`;
    document.getElementById('bt-breaks').innerHTML = `<p class="small" style="margin:0 0 8px">${OPT[bOpt]}, ${bHp} hedge (change with the buttons above).</p><table class="t"><thead><tr><th>Months</th><th class="n">n</th>${METHODS.map((m) => `<th class="n">${LABEL[m]}</th>`).join('')}</tr></thead><tbody>${groups.map((g) => {
      const rows = METHODS.map((m) => b.find((r) => r.group === g && r.method === m));
      const lo = d3.min(rows, (r) => r?.entropic);
      return `<tr><td>${esc(g.replace(/^period (\d): /, 'Tax period $1: ').replace(' to ', ' → '))}</td><td class="n">${int(rows[0]?.windows ?? 0)}</td>${rows.map((r) => `<td class="n">${r ? (r.entropic === lo ? `<b>${r.entropic.toFixed(4)}</b>` : r.entropic.toFixed(4)) : ''}</td>`).join('')}</tr>`;
    }).join('')}</tbody></table>`;
  };
  seg('bt-opt', () => breaks()); seg('bt-hp', () => breaks()); breaks();

  // ---- strip
  let unit = 'P';
  const strip = () => {
    const pw = bt.per_window.filter((r) => r.option === 'european' && r.hedge_price === 'spot');
    const band = pw.filter((r) => r.method === 'band'), dl = new Map(pw.filter((r) => r.method === 'delta').map((r) => [r.window, r]));
    const rows = band.map((r) => ({ w: r.window, d: r.start ? new Date(r.start) : null, v: r[unit] - (dl.get(r.window)?.[unit] ?? NaN) })).filter((r) => isFinite(r.v));
    const f = frame(document.getElementById('chart-strip'), 260, { top: 10, right: 16, bottom: 34, left: 70 }, 'Band network minus delta hedge by month');
    const hasDates = rows.every((r) => r.d);
    const x = hasDates ? d3.scaleTime().domain(d3.extent(rows, (r) => r.d)).range([0, f.w]) : d3.scaleLinear().domain([0, rows.length]).range([0, f.w]);
    const y = d3.scaleLinear().domain(d3.extent(rows.map((r) => r.v).concat(0))).nice().range([f.h, 0]);
    if (hasDates) f.g.append('rect').attr('x', x(new Date('2020-02-01'))).attr('width', x(new Date('2020-07-01')) - x(new Date('2020-02-01'))).attr('y', 0).attr('height', f.h).attr('fill', tv('--surface'));
    axes(f, x, y, { xFmt: hasDates ? d3.timeFormat('%Y') : null, yFmt: unit === 'P' ? d3.format('+.3f') : d3.format('+,.0f') });
    f.g.append('line').attr('x1', 0).attr('x2', f.w).attr('y1', y(0)).attr('y2', y(0)).attr('stroke', tv('--ink'));
    f.g.selectAll(null).data(rows).join('line').attr('x1', (r) => x(hasDates ? r.d : r.w)).attr('x2', (r) => x(hasDates ? r.d : r.w)).attr('y1', y(0)).attr('y2', (r) => y(r.v)).attr('stroke', (r) => (r.v >= 0 ? COL.band : tv('--nohedge'))).attr('stroke-width', 2)
      .on('mousemove', (ev, r) => showTip(`${r.d ? d3.timeFormat('%b %Y')(r.d) : 'month ' + r.w}<br>band − delta: ${unit === 'P' ? signed(r.v) : '₹' + d3.format('+,.0f')(r.v)}`, ev)).on('mouseleave', hideTip);
    const up = rows.filter((r) => r.v > 0).length;
    f.g.append('text').attr('class', 'note').attr('x', f.w).attr('y', 10).attr('text-anchor', 'end').text(`band network ahead in ${up} of ${rows.length} months`);
  };
  seg('bt-units', (v) => { unit = v; strip(); }); chart('chart-strip', strip, strip);

  // ---- reading (computed, verdicts quoted as the report states them)
  const cm = main.comparisons;
  const cnt = (pred) => cm.filter(pred).length;
  const nh = cm.filter((c) => c.versus === 'no_hedge'), nhOk = nh.filter((c) => verdictClass(c.verdict) === 'ok').length;
  const peers = cm.filter((c) => c.versus === 'feedforward' || c.versus === 'whalley_wilmott');
  const peersNone = peers.filter((c) => /no clear/.test(c.verdict)).length;
  const dlt = cm.filter((c) => c.versus === 'delta');
  const dltWorse = dlt.filter((c) => /more risky/.test(c.verdict));
  const s = (m) => main.summary.find((r) => r.option === 'european' && r.hedge_price === 'spot' && r.method === m);
  const allVar = Object.values(bt.variants).flatMap((v) => v.comparisons.filter((c) => c.versus === 'feedforward' || c.versus === 'whalley_wilmott'));
  const simV = sim?.status === 'ready' ? sim.verdicts : null;
  document.getElementById('nifty-reading').innerHTML = `
    <p>${simV ? `<b>In simulation the paper's result carries over.</b> With NIFTY's volatility and month length, the band network's loss is at most the feed-forward network's at ${simV.european.better}/${simV.european.n} costs for the European option and ${simV.lookback.better}/${simV.lookback.n} for the lookback (verdicts: ${esc(simV.european.verdict)}, ${esc(simV.lookback.verdict)}).` : ''}</p>
    <p><b>On real months, hedging clearly helps, but the hedgers are hard to tell apart.</b> Against no hedge, the band network is clearly less risky in ${nhOk} of ${nh.length} cases (both options, spot and futures). Against the feed-forward network and Whalley–Wilmott, ${peersNone} of ${peers.length} main-case comparisons are “no clear difference”, and ${allVar.filter((c) => /no clear/.test(c.verdict)).length} of ${allVar.length} across all four variants. ${dltWorse.length ? `Against plain delta hedging the band network is clearly more risky in ${dltWorse.length} of ${dlt.length} main-case comparisons (${dltWorse.map((c) => `${c.option}, ${c.hedge_price}`).join('; ')}); the rest are no clear difference.` : `Against plain delta hedging: no clear difference in all ${dlt.length}.`}</p>
    <p><b>What the band does buy is fewer trades.</b> On the European call with a spot hedge it spends ${rs(s('band').cost_rupees)} per lot a month on trading, against ${rs(s('feedforward').cost_rupees)} for the feed-forward network and ${rs(s('delta').cost_rupees)} for delta hedging. NIFTY's costs are small (chapter 07), so those savings are small next to the month-to-month spread of ${rs(s('band').std_rupees)}, and ${s('band').windows} months cannot separate risks this close. The method works as designed; at India's cost levels it has little room to matter.</p>`;
}

// ---------------------------------------------------------------- 09 tests

function testsChart() {
  const el = document.getElementById('chart-tests');
  const per = Object.entries(M.repo?.tests_per_file || {}).map(([k, v]) => ({ k: k.replace('tests/', ''), v })).sort((a, b) => b.v - a.v);
  function draw() {
    if (!per.length) { el.innerHTML = '<p class="small">Test counts unavailable in this export.</p>'; return; }
    const f = frame(el, 20 + per.length * 22, { top: 4, right: 40, bottom: 8, left: 170 }, 'Automated tests per file');
    const x = d3.scaleLinear().domain([0, d3.max(per, (p) => p.v)]).range([0, f.w]);
    const y = d3.scaleBand().domain(per.map((p) => p.k)).range([0, f.h]).padding(0.28);
    f.g.append('g').attr('class', 'axis').call(d3.axisLeft(y).tickSize(0)).select('.domain').remove();
    f.g.selectAll(null).data(per).join('rect').attr('x', 0).attr('y', (p) => y(p.k)).attr('height', y.bandwidth()).attr('width', (p) => x(p.v)).attr('fill', tv('--ink'));
    f.g.selectAll(null).data(per).join('text').attr('class', 'note').attr('x', (p) => x(p.v) + 6).attr('y', (p) => y(p.k) + y.bandwidth() / 2).attr('dy', '0.35em').text((p) => p.v);
  }
  chart('chart-tests', draw, draw);
}

// ---------------------------------------------------------------- navigation

function navigation() {
  const links = [...document.querySelectorAll('#toc a')];
  const secs = links.map((a) => document.querySelector(a.getAttribute('href')));
  const bar = document.getElementById('progress');
  const onScroll = () => {
    const h = document.documentElement;
    bar.style.width = `${(100 * h.scrollTop) / Math.max(1, h.scrollHeight - h.clientHeight)}%`;
    let k = 0;
    secs.forEach((s, i) => { if (s && s.getBoundingClientRect().top < 140) k = i; });
    links.forEach((a, i) => a.classList.toggle('active', i === k));
  };
  document.addEventListener('scroll', onScroll, { passive: true }); onScroll();
}

// ---------------------------------------------------------------- boot

function boot() {
  bindText();
  renderLedgers();
  navigation();
  heroChart(); problemChart(); responseChart(); hjbChart(); wwChart();
  fig2Chart(); fig4Chart(); cellsChart();
  truncation(); driftChart(); wwGapChart(); lookbackChart();
  labSection();
  volChart(); costChart(); spreadChart();
  niftyResults(); testsChart();
}

// Training histories are large (1 MB): load them after first paint.
function loadHistories() {
  return new Promise((resolve) => {
    if (D.histories) return resolve();
    const s = document.createElement('script'); s.src = 'data/histories.js';
    s.onload = () => { D.histories = window.NDH.histories; resolve(); }; s.onerror = () => resolve();
    document.head.appendChild(s);
  });
}

loadHistories().then(boot);
