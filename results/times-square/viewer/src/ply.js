/** Gaussian-splat PLY parsing (INRIA layout, SH degree 0).
 *
 * Produces GPU-ready SoA data for any backend:
 *   centers : Float32Array(3N)   world-space means
 *   cov     : Float32Array(6N)   3D covariance, order xx, xy, xz, yy, yz, zz
 *   colors  : Uint8Array(4N)     rgb (from SH DC term) + opacity (sigmoid) in alpha
 *   bounds  : {min, max, center, radius} of the splat means
 *
 * Handles binary_little_endian, binary_big_endian and ascii payloads, with a
 * typed-array fast path for the common all-float little-endian layout.
 */

export const SH_C0 = 0.28209479177387814;

const TYPE_SIZES = {
  char: 1, int8: 1, uchar: 1, uint8: 1,
  short: 2, int16: 2, ushort: 2, uint16: 2,
  int: 4, int32: 4, uint: 4, uint32: 4,
  float: 4, float32: 4, double: 8, float64: 8,
};

const NEEDED = ['x', 'y', 'z', 'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
  'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];


function parseHeader(bytes) {
  const HEADER_LIMIT = 1 << 20;
  const head = new TextDecoder('latin1').decode(bytes.subarray(0, Math.min(bytes.length, HEADER_LIMIT)));
  const marker = 'end_header';
  let end = -1, markerLen = 0;
  for (const nl of ['\r\n', '\n']) {
    const i = head.indexOf(marker + nl);
    if (i !== -1 && (end === -1 || i < end)) { end = i; markerLen = marker.length + nl.length; }
  }
  if (end === -1) throw new Error('PLY: end_header not found');
  const lines = head.slice(0, end).split(/\r?\n/);
  if (!lines[0].startsWith('ply')) throw new Error('PLY: bad magic');

  const header = { format: 'binary_little_endian', elements: [] };
  let el = null;
  for (const line of lines.slice(1)) {
    const tok = line.split(/\s+/);
    if (tok[0] === 'format') {
      header.format = tok[1];
    } else if (tok[0] === 'element') {
      el = { name: tok[1], count: parseInt(tok[2], 10), props: [], offset: 0 };
      header.elements.push(el);
    } else if (tok[0] === 'property' && el) {
      if (tok[1] === 'list') throw new Error('PLY: list properties are not supported');
      const size = TYPE_SIZES[tok[1]];
      if (!size) throw new Error(`PLY: unknown property type "${tok[1]}"`);
      el.props.push({ name: tok[2], type: tok[1], offset: el.offset });
      el.offset += size;
    }
  }
  header.dataOffset = end + markerLen;
  return header;
}


function columnGetter(header, el) {
  // Returns fn(propName, i) -> number for the vertex element.
  const stride = el.offset;
  const base = header.dataOffset;
  if (header.format === 'ascii') {
    const rows = header.rows;
    return (name, i) => parseFloat(rows[i][el.propMap[name].order]);
  }
  if (header.allFloatAligned) {
    const f32 = new Float32Array(header.bytes.buffer, base, Math.floor((header.bytes.length - base) / 4));
    return (name, i) => {
      const p = el.propMap[name];
      return f32[(i * stride + p.offset) / 4];
    };
  }
  const le = header.format === 'binary_little_endian';
  const dv = new DataView(header.bytes.buffer, base, header.bytes.length - base);
  return (name, i) => {
    const p = el.propMap[name];
    return dv[header.getterName(p.type)](i * stride + p.offset, le);
  };
}

const GETTERS = {
  char: 'getInt8', int8: 'getInt8', uchar: 'getUint8', uint8: 'getUint8',
  short: 'getInt16', int16: 'getInt16', ushort: 'getUint16', uint16: 'getUint16',
  int: 'getInt32', int32: 'getInt32', uint: 'getUint32', uint32: 'getUint32',
  float: 'getFloat32', float32: 'getFloat32', double: 'getFloat64', float64: 'getFloat64',
};


/** Parse an INRIA-layout splat PLY. `buffer` is an ArrayBuffer. */
export function parseSplatPly(buffer) {
  const bytes = new Uint8Array(buffer);
  const header = parseHeader(bytes);
  header.bytes = bytes;
  header.getterName = (t) => GETTERS[t];

  const el = header.elements.find((e) => e.name === 'vertex');
  if (!el) throw new Error('PLY: no vertex element');
  el.propMap = {};
  el.props.forEach((p, order) => { p.order = order; p.size = TYPE_SIZES[p.type]; el.propMap[p.name] = p; });
  for (const n of NEEDED) {
    if (!(n in el.propMap)) throw new Error(`PLY: missing property "${n}"`);
  }

  if (header.format === 'ascii') {
    const text = new TextDecoder('latin1').decode(bytes.subarray(header.dataOffset));
    header.rows = text.split('\n').filter((l) => l.trim()).map((l) => l.trim().split(/\s+/));
    if (header.rows.length < el.count) throw new Error('PLY: truncated ascii payload');
  } else {
    const need = header.dataOffset + el.count * el.offset;
    if (bytes.length < need) throw new Error(`PLY: truncated (want ${need} bytes, have ${bytes.length})`);
    header.allFloatAligned =
      el.props.every((p) => p.type === 'float' || p.type === 'float32') &&
      el.offset % 4 === 0 && el.props.every((p) => p.offset % 4 === 0) && header.dataOffset % 4 === 0;
  }

  const get = columnGetter(header, el);
  const n = el.count;
  const centers = new Float32Array(3 * n);
  const cov = new Float32Array(6 * n);
  const colors = new Uint8Array(4 * n);

  for (let i = 0; i < n; i++) {
    const x = get('x', i), y = get('y', i), z = get('z', i);
    centers[3 * i] = x; centers[3 * i + 1] = y; centers[3 * i + 2] = z;

    // color from SH degree-0 term + sigmoid opacity
    colors[4 * i] = Math.max(0, Math.min(255, Math.round((0.5 + SH_C0 * get('f_dc_0', i)) * 255)));
    colors[4 * i + 1] = Math.max(0, Math.min(255, Math.round((0.5 + SH_C0 * get('f_dc_1', i)) * 255)));
    colors[4 * i + 2] = Math.max(0, Math.min(255, Math.round((0.5 + SH_C0 * get('f_dc_2', i)) * 255)));
    const o = get('opacity', i);
    const a = 1 / (1 + Math.exp(-o));
    colors[4 * i + 3] = Math.max(0, Math.min(255, Math.round(a * 255)));

    // 3D covariance from scale (log) and rotation (quaternion, w first)
    const sx = Math.exp(get('scale_0', i)), sy = Math.exp(get('scale_1', i)), sz = Math.exp(get('scale_2', i));
    let qw = get('rot_0', i), qx = get('rot_1', i), qy = get('rot_2', i), qz = get('rot_3', i);
    const ql = Math.hypot(qw, qx, qy, qz) || 1;
    qw /= ql; qx /= ql; qy /= ql; qz /= ql;

    // R = quaternion to rotation, M = R * diag(s), Sigma = M * M^T
    const m00 = (1 - 2 * (qy * qy + qz * qz)) * sx, m01 = 2 * (qx * qy - qw * qz) * sy, m02 = 2 * (qx * qz + qw * qy) * sz;
    const m10 = 2 * (qx * qy + qw * qz) * sx, m11 = (1 - 2 * (qx * qx + qz * qz)) * sy, m12 = 2 * (qy * qz - qw * qx) * sz;
    const m20 = 2 * (qx * qz - qw * qy) * sx, m21 = 2 * (qy * qz + qw * qx) * sy, m22 = (1 - 2 * (qx * qx + qy * qy)) * sz;

    cov[6 * i] = m00 * m00 + m01 * m01 + m02 * m02;
    cov[6 * i + 1] = m00 * m10 + m01 * m11 + m02 * m12;
    cov[6 * i + 2] = m00 * m20 + m01 * m21 + m02 * m22;
    cov[6 * i + 3] = m10 * m10 + m11 * m11 + m12 * m12;
    cov[6 * i + 4] = m10 * m20 + m11 * m21 + m12 * m22;
    cov[6 * i + 5] = m20 * m20 + m21 * m21 + m22 * m22;
  }

  // Robust bounds: 1st/99th percentile per axis, so a few stray gaussians far
  // outside the scene cannot blow up the initial framing; the radius is the
  // farthest sampled splat inside the percentile box (half-diagonal fallback).
  const stride = Math.max(1, (n / 65536) | 0);
  const axes = [[], [], []];
  for (let i = 0; i < n; i += stride) {
    axes[0].push(centers[3 * i]); axes[1].push(centers[3 * i + 1]); axes[2].push(centers[3 * i + 2]);
  }
  const pct = (sorted, p) =>
    sorted.length ? sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(p * (sorted.length - 1))))] : 0;
  for (const a of axes) a.sort((x, y) => x - y);
  const pmin = [pct(axes[0], 0.01), pct(axes[1], 0.01), pct(axes[2], 0.01)];
  const pmax = [pct(axes[0], 0.99), pct(axes[1], 0.99), pct(axes[2], 0.99)];
  const center = [(pmin[0] + pmax[0]) / 2, (pmin[1] + pmax[1]) / 2, (pmin[2] + pmax[2]) / 2];
  let radius = 0;
  for (let i = 0; i < n; i += stride) {
    const x = centers[3 * i], y = centers[3 * i + 1], z = centers[3 * i + 2];
    if (x < pmin[0] || x > pmax[0] || y < pmin[1] || y > pmax[1] || z < pmin[2] || z > pmax[2]) continue;
    const d = Math.hypot(x - center[0], y - center[1], z - center[2]);
    if (d > radius) radius = d;
  }
  const halfDiag = 0.5 * Math.hypot(pmax[0] - pmin[0], pmax[1] - pmin[1], pmax[2] - pmin[2]);
  if (!isFinite(radius) || radius <= 0) radius = halfDiag || 1;
  radius = Math.max(radius, halfDiag * 0.5);
  return { count: n, centers, cov, colors, bounds: { min: pmin, max: pmax, center, radius } };
}
