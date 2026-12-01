/* Pizza Roll Counter inference worker: runs both models off the main thread.
   GPU (WebGPU) when the browser offers it, otherwise CPU (WebAssembly, multi-threaded when the page is
   cross-origin isolated). Files listed under meta.files are gzip+base64 parts (for hosts that only serve text). */
'use strict';
let meta, plate, plateMany, counter, backend, policy, S, P, OUT, models, make, verifiedPlate = false, verifiedCount = false;   // `ort` is the runtime's global
const IN_WORKER = typeof importScripts === 'function';  // this file also runs on the page itself as a last resort
function loadScript(url) {
  if (IN_WORKER) { importScripts(url); return Promise.resolve(); }
  return new Promise((res, rej) => { const s = document.createElement('script'); s.src = url; s.onload = res;
    s.onerror = () => rej(new Error('could not load ' + url)); document.head.appendChild(s); });
}

const gunzip = async buf => new Uint8Array(await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());

async function bytes(name) {
  const parts = meta.files && meta.files[name];
  if (!parts) {
    const gz = (meta.gz || []).includes(name);          // stored as name.gz (hosts with a per-file size limit)
    const r = await fetch(gz ? name + '.gz' : name);
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
    const buf = new Uint8Array(await r.arrayBuffer());
    return gz && buf[0] === 0x1f && buf[1] === 0x8b ? gunzip(buf) : buf;   // a host may already have unzipped it
  }
  const b64 = (await Promise.all(parts.map(p => fetch(p).then(r => { if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`); return r.text(); })))).join('');
  let gz;
  if (Uint8Array.fromBase64) gz = Uint8Array.fromBase64(b64);
  else { const bin = atob(b64); gz = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) gz[i] = bin.charCodeAt(i); }
  const stream = new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function init(forceCpu) {
  const t0 = performance.now();
  meta = await (await fetch('model.json')).json();
  const models_ = Promise.all([bytes('plate_finder.onnx'), bytes('pizza_counter.onnx')]);   // download while the runtime loads
  let gpu = null;
  try { gpu = forceCpu !== true && forceCpu !== 'cpu' && self.navigator.gpu && await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch (e) { gpu = null; }
  const info = gpu && gpu.info;
  if (info && (info.isFallbackAdapter || info.architecture === 'swiftshader') && forceCpu !== 'gpu') gpu = null;   // software GPU: the CPU is faster
  const jspi = typeof WebAssembly.Suspending === 'function';
  const rt = gpu ? (jspi ? ['ort.jspi.min.js', 'ort-wasm-simd-threaded.jspi'] : ['ort.webgpu.min.js', 'ort-wasm-simd-threaded.asyncify'])
                 : ['ort.wasm.min.js', 'ort-wasm-simd-threaded'];
  const wasm_ = bytes(rt[1] + '.wasm');
  if (typeof ort === 'undefined') await loadScript(rt[0]);
  const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;   // threads need isolation
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.wasmPaths = { mjs: new URL(rt[1] + '.mjs', self.location.href).href };
  ort.env.wasm.wasmBinary = await wasm_;
  const [pm, cm] = await models_;
  S = meta.counter.size; P = meta.plate.size; OUT = S / 4;
  make = async (model, ep, n) => ort.InferenceSession.create(model, {
    executionProviders: [ep], graphOptimizationLevel: 'all', freeDimensionOverrides: { n } });
  models = { pm, cm };
  backend = 'cpu';
  if (gpu) {
    try {
      plate = await make(pm, 'webgpu', meta.plate.views.gpu);              // one at a time: WebGPU session setup is not safe to overlap
      counter = await make(cm, 'webgpu', meta.counter.policies.gpu.views.length);
      backend = 'gpu';
    } catch (e) { plate = counter = null; }
  }
  if (backend === 'gpu') { try { await makeMany(); } catch (e) { plate = counter = null; backend = 'cpu'; } }
  if (backend === 'cpu') await useCpu();
  policy = { plateViews: meta.plate.views[backend], ...meta.counter.policies[backend] };
  const tLoad = performance.now() - t0, t1 = performance.now();
  let bench = 0;
  if (backend === 'gpu') {                    // GPU only: the first run compiles shaders, and a timed run lets the page reject a slow GPU
    await findPlate(new Float32Array(3 * P * P), new Float32Array(P * P).fill(1));
    await countRolls(new Float32Array(3 * S * S));
    bench = (await countRolls(new Float32Array(3 * S * S))).ms;
  }
  return { backend, threads, gpuName: info ? (info.description || info.vendor || '') : '', benchMs: Math.round(bench),
           loadMs: Math.round(tLoad), warmMs: Math.round(performance.now() - t1), views: policy.views.length, plateViews: policy.plateViews };
}

function hflip(src, C, n) {
  const out = new Float32Array(src.length);
  for (let c = 0; c < C; c++) for (let i = 0; i < n; i++) {
    const row = c * n * n + i * n;
    for (let j = 0; j < n; j++) out[row + j] = src[row + n - 1 - j];
  }
  return out;
}
function rot90(src, C, n, k) {             // same as numpy.rot90(a, k, axes=(-2, -1)) / torch.rot90(x, k, (2, 3))
  k = ((k % 4) + 4) % 4;
  if (!k) return src;
  const out = new Float32Array(src.length), nn = n * n;
  for (let c = 0; c < C; c++) {
    const o = c * nn;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const si = k === 1 ? j : k === 2 ? n - 1 - i : n - 1 - j;
      const sj = k === 1 ? n - 1 - i : k === 2 ? n - 1 - j : i;
      out[o + i * n + j] = src[o + si * n + sj];
    }
  }
  return out;
}

const looks = () => [].concat(meta.plate.refine || []).length;
async function makeMany() {                   // one session that takes every zoomed look of a round in a single run
  if (plateMany) { try { plateMany.release(); } catch (e) {} plateMany = null; }
  if (looks()) plateMany = await make(models.pm, backend === 'gpu' ? 'webgpu' : 'wasm', looks());
}
async function findMany(rgb, valid) {         // K squares stacked: rgb (K,3,P,P), valid (K,1,P,P)
  const K = looks(), t0 = performance.now();
  const r = await plateMany.run({ rgb: new ort.Tensor('float32', rgb, [K, 3, P, P]), valid: new ort.Tensor('float32', valid, [K, 1, P, P]) });
  return { circles: Array.from(r.circle.data), quality: Array.from(r.quality.data), ms: performance.now() - t0, backend };
}

async function useCpu() {                    // every bundle also runs on the CPU, so no restart is needed
  if (plate && backend === 'gpu') { try { plate.release(); counter.release(); } catch (e) {} }
  [plate, counter] = await Promise.all([make(models.pm, 'wasm', meta.plate.views.cpu), make(models.cm, 'wasm', meta.counter.policies.cpu.views.length)]);
  backend = 'cpu';
  policy = { plateViews: meta.plate.views.cpu, ...meta.counter.policies.cpu };
  await makeMany();
}
const finite = a => { for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) return false; return true; };

// Some GPUs/drivers return wrong numbers without raising an error. On the first real photo, one view is also run
// on the CPU; if the GPU disagrees, the worker switches to the CPU for good and returns the CPU's answer.
async function checkGpu(kind, inputs, gpuOut) {
  const one = kind === 'plate' ? await make(models.pm, 'wasm', 1) : await make(models.cm, 'wasm', 1);
  try {
    const cpu = await one.run(inputs);
    if (kind === 'plate') {
      const a = gpuOut, b = cpu.circle.data;
      return finite(a) && Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]), Math.abs(a[2] - b[2])) < 0.01 * b[2];
    }
    const a = gpuOut, b = cpu.heat.data;
    if (!finite(a)) return false;
    let d = 0; for (let i = 0; i < b.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
    return d < 0.05;
  } finally { one.release(); }
}

async function findPlate(rgb, valid, real) {
  const nv = policy.plateViews, x = new Float32Array(nv * 3 * P * P), v = new Float32Array(nv * P * P);
  x.set(rgb); v.set(valid);
  if (nv === 2) { x.set(hflip(rgb, 3, P), 3 * P * P); v.set(hflip(valid, 1, P), P * P); }
  const t0 = performance.now();
  const r = await plate.run({ rgb: new ort.Tensor('float32', x, [nv, 3, P, P]), valid: new ort.Tensor('float32', v, [nv, 1, P, P]) });
  const c = r.circle.data, q = r.quality.data;
  if (real && backend === 'gpu' && (!verifiedPlate || !finite(c))) {
    const ok = await checkGpu('plate', { rgb: new ort.Tensor('float32', rgb, [1, 3, P, P]), valid: new ort.Tensor('float32', valid, [1, 1, P, P]) }, c.slice(0, 3));
    verifiedPlate = ok;
    if (!ok) { await useCpu(); return findPlate(rgb, valid, true); }
  }
  let cx = c[0], cy = c[1], rr = c[2], qq = q[0];
  if (nv === 2) { cx = (cx + (P - 1 - c[3])) / 2; cy = (cy + c[4]) / 2; rr = (rr + c[5]) / 2; qq = (qq + q[1]) / 2; }
  return { circle: [cx, cy, rr], quality: qq, ms: performance.now() - t0, backend };
}

async function countRolls(crop, real) {
  const views = policy.views, nv = views.length, x = new Float32Array(nv * 3 * S * S);
  views.forEach(([k, f], i) => x.set(rot90(f ? hflip(crop, 3, S) : crop, 3, S, k), i * 3 * S * S));
  const t0 = performance.now();
  const r = await counter.run({ x: new ort.Tensor('float32', x, [nv, 3, S, S]) });
  const ms = performance.now() - t0, all = r.heat.data, heat = new Float32Array(OUT * OUT);
  if (real && backend === 'gpu' && (!verifiedCount || !finite(all))) {   // view 0 is the crop as-is
    const ok = await checkGpu('count', { x: new ort.Tensor('float32', crop, [1, 3, S, S]) }, all.subarray(0, OUT * OUT));
    verifiedCount = ok;
    if (!ok) { await useCpu(); return countRolls(crop, true); }
  }
  const mk = r.mask ? r.mask.data : null, MS = mk ? Math.round(Math.sqrt(mk.length / nv)) : 0, mask = mk ? new Float32Array(MS * MS) : null;
  views.forEach(([k, f], i) => {                // undo each view, then average
    let h = all.slice(i * OUT * OUT, (i + 1) * OUT * OUT);
    h = rot90(h, 1, OUT, -k);
    if (f) h = hflip(h, 1, OUT);
    for (let j = 0; j < h.length; j++) heat[j] += h[j] / nv;
    if (mk) {
      let m = mk.slice(i * MS * MS, (i + 1) * MS * MS);
      m = rot90(m, 1, MS, -k);
      if (f) m = hflip(m, 1, MS);
      for (let j = 0; j < m.length; j++) mask[j] += m[j] / nv;
    }
  });
  // roll rectangles (stride 4): log long, log short side, cos 2θ, sin 2θ, centre offset x, y (plate radii), averaged over views
  const gk = r.geo ? r.geo.data : null, O2 = OUT * OUT, geo = gk ? new Float32Array(6 * O2) : null;
  if (gk) views.forEach(([k, f], i) => {
    const ch = [];
    for (let c = 0; c < 6; c++) {
      let g = gk.slice((i * 6 + c) * O2, (i * 6 + c + 1) * O2);
      g = rot90(g, 1, OUT, -k); if (f) g = hflip(g, 1, OUT); ch.push(g);
    }
    const sc = (k & 1) ? -1 : 1, ss = sc * (f ? -1 : 1);   // a quarter turn shifts 2θ by 180°, a mirror negates it
    for (let j = 0; j < O2; j++) {
      let dy = ch[5][j], dx = ch[4][j];
      for (let t = 0; t < (k & 3); t++) { const ny = dx, nx = -dy; dy = ny; dx = nx; }   // undo the view's turns
      if (f) dx = -dx;
      geo[j] += ch[0][j] / nv; geo[O2 + j] += ch[1][j] / nv; geo[2 * O2 + j] += sc * ch[2][j] / nv;
      geo[3 * O2 + j] += ss * ch[3][j] / nv; geo[4 * O2 + j] += dx / nv; geo[5 * O2 + j] += dy / nv;
    }
  });
  const cells = [], vals = [], rects = [], thr = policy.thr;
  for (let i = 0; i < OUT; i++) for (let j = 0; j < OUT; j++) {
    const v = heat[i * OUT + j];
    if (v <= thr) continue;
    let peak = true;                            // ties broken in raster order: one peak per flat top
    for (let di = -1; di <= 1 && peak; di++) for (let dj = -1; dj <= 1; dj++) {
      const a = i + di, b = j + dj;
      if ((di || dj) && a >= 0 && b >= 0 && a < OUT && b < OUT) {
        const nb = heat[a * OUT + b];
        if ((di < 0 || (di === 0 && dj < 0)) ? nb >= v : nb > v) { peak = false; break; }
      }
    }
    if (peak) {
      cells.push([(j + 0.5) * 4 - 0.5, (i + 0.5) * 4 - 0.5, i, j]); vals.push(v);
      if (geo) { const q = i * OUT + j;                   // [dx, dy, long, short, θ]: plate radii, radians
        rects.push([geo[4 * O2 + q], geo[5 * O2 + q], Math.exp(geo[q]), Math.exp(geo[O2 + q]), 0.5 * Math.atan2(geo[3 * O2 + q], geo[2 * O2 + q])]); }
    }
  }
  mergeTwins(heat, cells, vals, rects);
  const labels = mask ? splitRolls(mask, crop, cells, MS) : null;
  if (labels && geo) snapRects(labels, MS, cells, rects);
  return { count: cells.length, dots: cells.map(c => [c[0], c[1]]), peaks: vals, thr, labels, size: MS, out: OUT, ms, backend, rects: geo ? rects : null };
}

// One roll split into two peaks (a roll half under another): two peaks closer than half the plate's typical roll
// spacing whose heat stays high all the way between them (no valley) are one roll. Real neighbours are >= 0.53 of
// the spacing apart with a valley <= 0.53 of the weaker peak; the twins in the data were 0.34-0.47 apart, valley >= 0.78.
function mergeTwins(heat, cells, vals, rects) {
  if (cells.length < 3) return;
  const o = vals.map((v, k) => k).sort((a, b) => vals[b] - vals[a]);
  const nnd = cells.map((c, a) => Math.min(...cells.map((d, b) => a === b ? 1e9 : Math.hypot(c[2] - d[2], c[3] - d[3]))));
  const L = nnd.slice().sort((a, b) => a - b)[nnd.length >> 1];
  const at = (y, x) => { const y0 = Math.floor(y), x0 = Math.floor(x), fy = y - y0, fx = x - x0, g = (a, b) => heat[Math.min(OUT - 1, a) * OUT + Math.min(OUT - 1, b)];
    return (1 - fy) * ((1 - fx) * g(y0, x0) + fx * g(y0, x0 + 1)) + fy * ((1 - fx) * g(y0 + 1, x0) + fx * g(y0 + 1, x0 + 1)); };
  const keep = [];
  for (const k of o) {
    const twin = keep.some(m => {
      const a = cells[m], b = cells[k];
      if (Math.hypot(a[2] - b[2], a[3] - b[3]) >= 0.5 * L) return false;
      let lo = 1; for (let t = 0; t <= 1.0001; t += 1 / 24) lo = Math.min(lo, at(a[2] + t * (b[2] - a[2]), a[3] + t * (b[3] - a[3])));
      return lo >= 0.65 * vals[k];
    });
    if (!twin) keep.push(k);
  }
  if (keep.length === cells.length) return;
  keep.sort((a, b) => a - b);                              // keep raster order
  const c2 = keep.map(k => cells[k]), v2 = keep.map(k => vals[k]), r2 = keep.map(k => rects[k]);
  cells.length = vals.length = 0; cells.push(...c2); vals.push(...v2);
  if (rects.length) { rects.length = 0; rects.push(...r2); }
}

// Snap each roll's predicted rectangle onto its own pixels: fit a rotated rectangle (principal axes, 2-98% extents)
// to the roll's watershed region; use it when it agrees with the prediction (centre, size, angle), else keep the prediction.
const SNAP = 0.5;                                        // how far to move toward the roll's own pixels
function snapRects(lab, n, cells, rects) {
  const R = meta.plate_frac * S, k = S / n, sx = [], sy = [], sxx = [], syy = [], sxy = [], cnt = [], pts = cells.map(() => []);
  for (let p = 0; p < n * n; p++) { const l = lab[p]; if (l >= 0 && l < cells.length) pts[l].push(p); }
  rects.forEach((r, i) => {
    const P = pts[i]; if (P.length < 30) return;
    let mx = 0, my = 0; for (const p of P) { mx += (p % n + 0.5) * k - 0.5; my += (((p / n) | 0) + 0.5) * k - 0.5; } mx /= P.length; my /= P.length;
    let cxx = 0, cyy = 0, cxy = 0;
    for (const p of P) { const x = (p % n + 0.5) * k - 0.5 - mx, y = (((p / n) | 0) + 0.5) * k - 0.5 - my; cxx += x * x; cyy += y * y; cxy += x * y; }
    const th = 0.5 * Math.atan2(2 * cxy, cxx - cyy), ux = Math.cos(th), uy = Math.sin(th);
    const a = [], b = [];
    for (const p of P) { const x = (p % n + 0.5) * k - 0.5 - mx, y = (((p / n) | 0) + 0.5) * k - 0.5 - my; a.push(x * ux + y * uy); b.push(-x * uy + y * ux); }
    a.sort((p, q) => p - q); b.sort((p, q) => p - q);
    const q = (v, f) => v[Math.min(v.length - 1, Math.max(0, Math.round(f * (v.length - 1))))];
    const a0 = q(a, 0.02), a1 = q(a, 0.98), b0 = q(b, 0.02), b1 = q(b, 0.98);
    let lo = a1 - a0, sh = b1 - b0, ang = th;
    const cx = mx + ux * (a0 + a1) / 2 - uy * (b0 + b1) / 2, cy = my + uy * (a0 + a1) / 2 + ux * (b0 + b1) / 2;
    if (sh > lo) { [lo, sh] = [sh, lo]; ang += Math.PI / 2; }
    const [dx, dy, pl, ps, pt] = r, pcx = cells[i][0] + dx * R, pcy = cells[i][1] + dy * R;
    let dth = Math.abs(((ang - pt) % Math.PI + Math.PI) % Math.PI); dth = Math.min(dth, Math.PI - dth);
    const ok = Math.hypot(cx - pcx, cy - pcy) < 0.3 * pl * R && lo * sh > 0.55 * pl * ps * R * R && lo * sh < 1.5 * pl * ps * R * R
      && (pl < 1.15 * ps || dth < 0.45);
    if (!ok) return;
    const w = SNAP, t2 = pt + Math.atan2(Math.sin(2 * (ang - pt)), Math.cos(2 * (ang - pt))) / 2 * w;   // blend, angles mod 180
    rects[i] = [dx + w * ((cx - cells[i][0]) / R - dx), dy + w * ((cy - cells[i][1]) / R - dy), pl + w * (lo / R - pl), ps + w * (sh / R - ps), t2];
  });
}

// One region per counted roll, at full resolution: the model's roll mask, split between rolls by a marker-controlled
// watershed on the photo's own edges (seeds = the counted centres), so touching rolls part along the real crease.
// Roll pixels no seed can reach get -2 (a roll the count may have missed); background -1.
function splitRolls(mask, crop, dots, n) {
  const nn = n * n, lab = new Int16Array(nn).fill(-1), fg = new Uint8Array(nn);
  for (let i = 0; i < nn; i++) fg[i] = mask[i] > 0.5 ? 1 : 0;
  const L = new Float32Array(nn);
  for (let i = 0; i < nn; i++) L[i] = 0.299 * crop[i] + 0.587 * crop[nn + i] + 0.114 * crop[2 * nn + i];
  const B = 64, g = new Uint8Array(nn);                  // Sobel edge strength, 64 levels
  for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) {
    const p = y * n + x, a = L[p - n - 1], b = L[p - n], c = L[p - n + 1], d = L[p - 1], e = L[p + 1], f = L[p + n - 1], h = L[p + n], k = L[p + n + 1];
    const gx = (c + 2 * e + k) - (a + 2 * d + f), gy = (f + 2 * h + k) - (a + 2 * b + c);
    g[p] = Math.min(B - 1, Math.round(Math.hypot(gx, gy) * 40));
  }
  const q = Array.from({ length: B }, () => []);
  dots.forEach(([x, y], i) => {
    const cx = Math.round((x + 0.5) * n / S - 0.5), cy = Math.round((y + 0.5) * n / S - 0.5);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) {
      const yy = cy + a, xx = cx + b; if (yy < 0 || xx < 0 || yy >= n || xx >= n) continue;
      const p = yy * n + xx; if (lab[p] === -1) { lab[p] = i; q[0].push(p); }
    }
  });
  for (let lv = 0; lv < B; lv++) {                       // priority flood: low edges first, so regions meet on creases
    const bucket = q[lv];
    while (bucket.length) {
      const p = bucket.pop(), y = (p / n) | 0, x = p - y * n, l = lab[p];
      if (x > 0) visit(p - 1); if (x < n - 1) visit(p + 1); if (y > 0) visit(p - n); if (y < n - 1) visit(p + n);
      function visit(o) { if (lab[o] === -1 && fg[o]) { lab[o] = l; const lv2 = Math.max(lv, g[o]); q[lv2].push(o); } }
    }
  }
  for (let i = 0; i < nn; i++) if (fg[i] && lab[i] === -1) lab[i] = -2;
  for (let pass = 0; pass < 2; pass++) {                 // smooth ragged edges: 3x3 majority vote
    const src = lab.slice();
    for (let y = 1; y < n - 1; y++) for (let x = 1; x < n - 1; x++) {
      const p = y * n + x, cnt = new Map();
      for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const v = src[p + a * n + b]; cnt.set(v, (cnt.get(v) || 0) + 1); }
      let best = src[p], bc = 0; for (const [v, c] of cnt) if (c > bc) { bc = c; best = v; }
      if (bc >= 5) lab[p] = best;
    }
  }
  const seen = new Uint8Array(nn), keep = new Map();     // one solid piece per roll: keep its largest fragment
  const comps = [];
  for (let s0 = 0; s0 < nn; s0++) {
    const l = lab[s0]; if (l < 0 || seen[s0]) continue;
    const st = [s0], px = []; seen[s0] = 1;
    while (st.length) { const p = st.pop(); px.push(p); const y = (p / n) | 0, x = p - y * n;
      for (const o of [x > 0 ? p - 1 : -1, x < n - 1 ? p + 1 : -1, y > 0 ? p - n : -1, y < n - 1 ? p + n : -1])
        if (o >= 0 && !seen[o] && lab[o] === l) { seen[o] = 1; st.push(o); } }
    comps.push([l, px]);
    if (!keep.has(l) || keep.get(l).length < px.length) keep.set(l, px);
  }
  for (const [l, px] of comps) if (keep.get(l) !== px) for (const p of px) lab[p] = -1;
  return lab;
}

async function handle(d) {
  if (d.type === 'init') return init(d.forceCpu);
  if (d.type === 'find') return findPlate(d.rgb, d.valid, true);
  if (d.type === 'findMany') return findMany(d.rgb, d.valid);
  return countRolls(d.crop, true);
}
if (!IN_WORKER) self.PizzaEngine = { handle };
else self.onmessage = async (e) => {
  const { id, type } = e.data;
  try {
    const out = await handle(e.data);
    self.postMessage({ id, ok: true, ...out });
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err && err.message || err) });
  }
};
