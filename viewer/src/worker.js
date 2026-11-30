/** Worker: fetches + parses the splat PLY, then depth-sorts splats on demand.
 *
 * Sorting: 16-bit counting sort (one pass to bucket view-space distance, one
 * scatter pass) producing back-to-front order — O(N), no comparison sorts.
 * The sorted index buffer is transferred to the main thread (which returns it
 * with the next request) to avoid per-sort allocation churn.
 */
import { parseSplatPly } from './ply.js';

const BUCKETS = 1 << 16;

let splatCount = 0;
let centers = null;      // Float32Array(3N), owned by this worker
let dist = null;         // Float32Array(N), scratch
let bucket = null;       // Uint32Array(N), scratch
let counts = new Uint32Array(BUCKETS);
let starts = new Uint32Array(BUCKETS);
let order = null;        // ping-pong buffer, main thread returns it between sorts
let sortId = 0;

function sortBackToFront(view) {
  const n = splatCount;
  if (n === 0) return order;
  // view is column-major; row 2 (elements 2,6,10,14) extracts camera-space z.
  // Camera looks down -z, so distance in front = -z_cam.
  const a = view[2], b = view[6], c = view[10], d = view[14];
  let zmin = Infinity, zmax = -Infinity;
  for (let i = 0, j = 0; i < n; i++, j += 3) {
    const t = -(a * centers[j] + b * centers[j + 1] + c * centers[j + 2] + d);
    dist[i] = t;
    if (t < zmin) zmin = t;
    if (t > zmax) zmax = t;
  }
  if (!isFinite(zmin) || zmax - zmin < 1e-12) { for (let i = 0; i < n; i++) order[i] = i; return order; }

  const scale = (BUCKETS - 1) / (zmax - zmin);
  counts.fill(0);
  for (let i = 0; i < n; i++) {
    const k = ((dist[i] - zmin) * scale) | 0;
    bucket[i] = k;
    counts[k]++;
  }
  // descending offsets: bucket 0 (nearest) is scattered last
  let acc = 0;
  for (let k = BUCKETS - 1; k >= 0; k--) { starts[k] = acc; acc += counts[k]; }
  for (let i = 0; i < n; i++) order[starts[bucket[i]]++] = i;
  return order;
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'load') {
      const res = await fetch(m.url);
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${m.url}`);
      const d = parseSplatPly(await res.arrayBuffer());
      splatCount = d.count;
      centers = d.centers;                       // keep a copy here for sorting
      dist = new Float32Array(d.count);
      bucket = new Uint32Array(d.count);
      self.postMessage({
        type: 'splats', count: d.count, centers: d.centers, cov: d.cov,
        colors: d.colors, bounds: d.bounds,
      }, [d.cov.buffer, d.colors.buffer]);      // centers copied, not transferred
    } else if (m.type === 'sort') {
      if (!centers) return;
      if (m.order && m.order.length === splatCount) order = m.order;
      if (!order || order.length !== splatCount) order = new Uint32Array(splatCount);
      const out = sortBackToFront(m.view);
      self.postMessage({ type: 'order', id: m.id, order: out }, [out.buffer]);
      order = null;
    } else if (m.type === 'dispose') {
      close();
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err && err.message ? String(err.message) : String(err) });
  }
};
