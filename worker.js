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
  views.forEach(([k, f], i) => {                // undo each view, then average
    let h = all.slice(i * OUT * OUT, (i + 1) * OUT * OUT);
    h = rot90(h, 1, OUT, -k);
    if (f) h = hflip(h, 1, OUT);
    for (let j = 0; j < h.length; j++) heat[j] += h[j] / nv;
  });
  const cells = [], thr = policy.thr;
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
    if (peak) cells.push([(j + 0.5) * 4 - 0.5, (i + 0.5) * 4 - 0.5]);
  }
  return { count: cells.length, dots: cells, ms, backend };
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
