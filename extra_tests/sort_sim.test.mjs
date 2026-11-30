// Simulation of the WebGPU counting sort (viewer/src/backends/webgpu.js
// SORT_WGSL) with identical sequential semantics: verifies that the
// bucketing, prefix-scan and atomic-scatter logic produces a valid
// back-to-front order. Run: node extra_tests/sort_sim.test.mjs
const BUCKETS = 4096;

function gpuCountingSort(depths, view) {
  // view is column-major; row 2 extracts camera-space z (camera looks -z)
  const [a, b, c, d] = [view[2], view[6], view[10], view[14]];
  const n = depths.length / 3;
  const keys = new Uint32Array(n);
  const counts = new Uint32Array(BUCKETS);
  const starts = new Uint32Array(BUCKETS);
  const order = new Uint32Array(n);

  // pass 1: depth per splat + min/max
  let zmin = Infinity, zmax = -Infinity;
  const dist = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    dist[i] = -(a * depths[3 * i] + b * depths[3 * i + 1] + c * depths[3 * i + 2] + d);
    zmin = Math.min(zmin, dist[i]);
    zmax = Math.max(zmax, dist[i]);
  }
  // pass 2: key = (zmax - d)/range, farthest -> bucket 0; histogram
  for (let i = 0; i < n; i++) {
    const t = Math.min(Math.max((zmax - dist[i]) / (zmax - zmin), 0), 1);
    const k = Math.min(BUCKETS - 1, Math.floor(t * (BUCKETS - 1)));
    keys[i] = k;
    counts[k]++;
  }
  // pass 3: exclusive prefix sum, bucket 0 first
  let run = 0;
  for (let k = 0; k < BUCKETS; k++) { starts[k] = run; run += counts[k]; }
  // pass 4: atomic scatter (within-bucket order arbitrary -> emulate)
  for (let i = 0; i < n; i++) order[starts[keys[i]]++] = i;
  return order;
}

let failed = 0;
function check(name, ok, extra = '') {
  if (!ok) { console.error(`FAIL ${name} ${extra}`); failed++; }
}

// deterministic pseudo-random cloud (also matches worker.js semantics)
let seed = 42;
const rand = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
for (const n of [1, 255, 256, 257, 5000, 100000]) {
  const pts = new Float32Array(3 * n);
  for (let i = 0; i < 3 * n; i++) pts[i] = rand() * 20 - 10;
  const view = [0.9, 0, 0.1, 0, 0.1, 0.9, 0, 0, 0.1, 0, 0.9, 0, 1, 2, 3, 1];
  const order = gpuCountingSort(pts, view);
  // order is a permutation
  check(`perm n=${n}`, new Set(order).size === n && order.length === n);
  // back-to-front: depth (=-z) non-increasing along the order, up to the
  // within-bucket span (range/BUCKETS) — within a bucket the GPU scatter
  // order is arbitrary, which is the accepted approximation for blending
  const [a, b, c, d] = [view[2], view[6], view[10], view[14]];
  const zs = Array.from(order).map((i) => -(a * pts[3 * i] + b * pts[3 * i + 1] + c * pts[3 * i + 2] + d));
  const zmin = Math.min(...zs), zmax = Math.max(...zs);
  const span = (zmax - zmin) / BUCKETS + 1e-6;
  let ok = true, prev = Infinity;
  for (const z of zs) {
    if (z > prev + span) { ok = false; break; }
    prev = z;
  }
  check(`back-to-front n=${n}`, ok);
}
// degenerate: all splats at one depth -> identity-ish order, still a permutation
const flat = new Float32Array(300);  // 100 splats, all (1,2,3)
for (let i = 0; i < 100; i++) { flat[3 * i] = 1; flat[3 * i + 1] = 2; flat[3 * i + 2] = 3; }
const o2 = gpuCountingSort(flat, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
check('flat perm', new Set(o2).size === 100);

if (failed) { console.error(`${failed} sort simulation test(s) failed`); process.exit(1); }
console.log('sort_sim: all tests passed');
