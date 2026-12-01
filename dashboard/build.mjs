// Build the dashboard into dashboard/dist: one HTML page, one script, one stylesheet, self-hosted
// fonts, KaTeX rendered at build time (no maths runtime), and the exported data.
//   node dashboard/build.mjs        (after python scripts/export_dashboard.py)
// The result opens straight from disk (file://) or from any static host.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(here, 'node_modules', 'x.js'));
const esbuild = require('esbuild');
const katex = require('katex');

const src = path.join(here, 'src');
const dist = path.join(here, 'dist');
const nm = path.join(here, 'node_modules');
fs.rmSync(dist, { recursive: true, force: true });
fs.mkdirSync(path.join(dist, 'assets', 'fonts'), { recursive: true });

// 1. the Lab's worker, bundled to a string the page turns into a Blob worker (works from file://)
const worker = await esbuild.build({ entryPoints: [path.join(src, 'worker.js')], bundle: true, format: 'iife', minify: true, write: false, target: 'es2020' });
const workerSrc = worker.outputFiles[0].text;

// 2. the page script
await esbuild.build({
  entryPoints: [path.join(src, 'main.js')], bundle: true, format: 'iife', minify: true, target: 'es2020',
  outfile: path.join(dist, 'assets', 'app.js'), define: { __WORKER_SRC__: JSON.stringify(workerSrc) }, legalComments: 'none',
});

// 3. HTML with KaTeX rendered at build time
let html = fs.readFileSync(path.join(src, 'index.html'), 'utf8');
const render = (tex, display) => katex.renderToString(tex.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&'), { displayMode: display, throwOnError: true, output: 'html', strict: 'ignore' });
let nTex = 0;
html = html.replace(/<texd>([\s\S]*?)<\/texd>/g, (_, t) => { nTex++; return render(t, true); });
html = html.replace(/<tex>([\s\S]*?)<\/tex>/g, (_, t) => { nTex++; return render(t, false); });
fs.writeFileSync(path.join(dist, 'index.html'), html);

// 4. styles, KaTeX css + fonts, our fonts (latin subsets only)
fs.copyFileSync(path.join(src, 'styles.css'), path.join(dist, 'assets', 'styles.css'));
const kdir = path.join(nm, 'katex', 'dist');
fs.copyFileSync(path.join(kdir, 'katex.min.css'), path.join(dist, 'assets', 'katex.min.css'));
fs.cpSync(path.join(kdir, 'fonts'), path.join(dist, 'assets', 'fonts'), { recursive: true, filter: (f) => fs.statSync(f).isDirectory() || f.endsWith('.woff2') });
const katexCss = fs.readFileSync(path.join(dist, 'assets', 'katex.min.css'), 'utf8')
  .replace(/,url\(fonts\/[^)]+\.woff\) format\("woff"\)/g, '').replace(/,url\(fonts\/[^)]+\.ttf\) format\("truetype"\)/g, '');
fs.writeFileSync(path.join(dist, 'assets', 'katex.min.css'), katexCss);
const faces = [
  ['Source Serif 4', '@fontsource/source-serif-4', 'source-serif-4-latin', [[400, 'normal'], [400, 'italic'], [600, 'normal']]],
  ['IBM Plex Sans', '@fontsource/ibm-plex-sans', 'ibm-plex-sans-latin', [[400, 'normal'], [500, 'normal'], [600, 'normal']]],
  ['IBM Plex Mono', '@fontsource/ibm-plex-mono', 'ibm-plex-mono-latin', [[400, 'normal'], [500, 'normal']]],
];
let fontCss = '/* Source Serif 4 and IBM Plex: SIL Open Font License 1.1 */\n';
for (const [family, pkg, prefix, variants] of faces) {
  for (const [w, s] of variants) {
    const file = `${prefix}-${w}-${s}.woff2`;
    fs.copyFileSync(path.join(nm, pkg, 'files', file), path.join(dist, 'assets', 'fonts', file));
    fontCss += `@font-face{font-family:"${family}";font-style:${s};font-weight:${w};font-display:swap;src:url(fonts/${file}) format("woff2");}\n`;
  }
}
fs.writeFileSync(path.join(dist, 'assets', 'fonts.css'), fontCss);

// 5. data
fs.cpSync(path.join(here, 'site', 'data'), path.join(dist, 'data'), { recursive: true });

const size = (p) => fs.statSync(p).size;
console.log(`built ${dist}: ${nTex} equations, app.js ${(size(path.join(dist, 'assets', 'app.js')) / 1024).toFixed(0)} KB`);
