/** WebGPU Gaussian-splat backend.
 *
 * Mirrors the WebGL2 backend: splats in a storage buffer (SoA struct),
 * back-to-front order in a u32 storage buffer (vertex shader indirections
 * through it, so re-sorting is one buffer upload), EWA-projected 2D
 * Gaussians, premultiplied-over blending, frustum lines drawn first with
 * depth write, and active camera frames projectively textured from a 2D
 * texture array (one layer per camera slot).
 *
 * Sorting runs on the GPU when the module validates: a 4096-bucket counting
 * sort by view-space depth (key pass with workgroup-reduced atomic min/max,
 * histogram pass, single-workgroup prefix scan, atomic scatter) encoded as
 * compute passes in the same command stream as the render pass. For 1M
 * splats this stays well inside a 16 ms frame on an RTX 3060 Ti; within-bucket
 * order is arbitrary, which is fine for blending (one bucket spans
 * range/4096 of depth). If the sort shaders fail to validate we fall back to
 * the shared CPU sort worker (gpuSort = false).
 */
import { MAX_PROJECTORS } from '../constants.js';

const UNIFORM_SIZE = 1440;  // see _writeUniforms for the layout
const SORT_BUCKETS = 4096;
const SORT_WG = 256;

export const WGSL = /* wgsl */`
struct Splat {
  pos: vec4f,
  covA: vec4f,   // xx, xy, xz
  covB: vec4f,   // yy, yz, zz
  color: vec4f,  // rgb, opacity in [0, 1]
};

struct Uniforms {
  view: mat4x4f,
  proj: mat4x4f,
  viewport: vec2f,
  focal: vec2f,
  projStrength: f32,
  projCount: u32,
  projView: array<mat4x4f, ${MAX_PROJECTORS}>,
  projScale: array<vec4f, ${MAX_PROJECTORS}>,  // vec4 (16B stride): uniform arrays must align to 16
};

@group(0) @binding(0) var<uniform> U: Uniforms;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var frames: texture_2d_array<f32>;
@group(1) @binding(0) var<storage, read> splats: array<Splat>;
@group(1) @binding(1) var<storage, read> order: array<u32>;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) color: vec4f,
  @location(2) conic: vec3f,
  @location(3) quad: vec2f,
};

@vertex
fn vsMain(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
  var corners = array<vec2f, 4>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0));
  let s = splats[order[ii]];
  let cam = U.view * vec4f(s.pos.xyz, 1.0);
  let dist = -cam.z;
  let clip = U.proj * cam;
  let lim = 1.3 * clip.w;
  var out: VSOut;
  if (dist < 0.02 || abs(clip.x) > lim || abs(clip.y) > lim ||
      clip.z < -clip.w || clip.z > clip.w) {
    out.pos = vec4f(2.0, 2.0, 2.0, 1.0);  // clipped away
    return out;
  }

  // 3D covariance in camera space
  let Vrk = mat3x3f(s.covA.x, s.covA.y, s.covA.z,
                    s.covA.y, s.covB.x, s.covB.y,
                    s.covA.z, s.covB.y, s.covB.z);
  let Rv = mat3x3f(U.view[0].xyz, U.view[1].xyz, U.view[2].xyz);
  let Vcam = Rv * Vrk * transpose(Rv);

  // Jacobian of pixel coords (u right, v down) wrt camera coords (z backwards)
  let iz = 1.0 / dist;
  let iz2 = iz * iz;
  let J = mat3x3f(U.focal.x * iz, 0.0, 0.0,
                  0.0, -U.focal.y * iz, 0.0,
                  U.focal.x * cam.x * iz2, -U.focal.y * cam.y * iz2, 0.0);
  let S = J * Vcam * transpose(J);

  let sa = S[0][0] + 0.3;   // + low-pass filter for sampling aliasing
  let sb = S[0][1];
  let sc = S[1][1] + 0.3;
  let mid = 0.5 * (sa + sc);
  let rad = length(vec2f(sa - mid, sb));
  let l1 = mid + rad;
  let l2 = max(mid - rad, 0.05);
  let theta = 0.5 * atan2(sb, sa - sc);
  let e1 = vec2f(cos(theta), sin(theta));
  let e2 = vec2f(-sin(theta), cos(theta));

  let corner = corners[vi];
  let off = (2.0 * sqrt(l1) * corner.x) * e1 + (2.0 * sqrt(l2) * corner.y) * e2;
  let ndc = clip.xy / clip.w + vec2f(2.0 * off.x / U.viewport.x, -2.0 * off.y / U.viewport.y);

  let det = max(sa * sc - sb * sb, 1e-12);
  out.pos = vec4f(ndc, clip.z / clip.w, 1.0);
  out.world = s.pos.xyz;
  out.color = s.color;
  out.conic = vec3f(sc / det, -sb / det, sa / det);
  out.quad = off;
  return out;
}

@fragment
fn fsMain(in: VSOut) -> @location(0) vec4f {
  let p = exp(-0.5 * (in.conic.x * in.quad.x * in.quad.x + 2.0 * in.conic.y * in.quad.x * in.quad.y
                      + in.conic.z * in.quad.y * in.quad.y));
  let alpha = in.color.a * p;
  if (alpha < 0.004) { discard; }

  var col = in.color.rgb;
  for (var i: i32 = 0; i < i32(U.projCount); i++) {
    let clip = U.projView[i] * vec4f(in.world, 1.0);
    if (clip.w <= 0.0) { continue; }              // zero matrix = inactive slot
    // NDC y is up, frame rows grow down: flip v
    let uv = vec2f(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { continue; }
    let f = textureSampleLevel(frames, samp, vec3f(uv * U.projScale[i].xy, f32(i)), 0.0, vec2f(0.0, 0.0));
    col = mix(col, f.rgb, U.projStrength * f.a);  // projective texturing
  }
  return vec4f(col * alpha, alpha);               // premultiplied
}

struct LineOut {
  @builtin(position) pos: vec4f,
  @location(0) col: vec4f,
};

@vertex
fn vsLines(@location(0) p: vec3f, @location(1) c: vec4f) -> LineOut {
  var out: LineOut;
  out.pos = U.proj * U.view * vec4f(p, 1.0);
  out.col = c;
  return out;
}

@fragment
fn fsLines(in: LineOut) -> @location(0) vec4f {
  return vec4f(in.col.rgb * in.col.a, in.col.a);
}
`;


export const SORT_WGSL = /* wgsl */`
struct SortUniforms {
  view: mat4x4f,
  count: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> su: SortUniforms;
@group(0) @binding(1) var<storage, read> splats: array<vec4f>;  // 4 vec4 per splat, [i*4].xyz = center
@group(0) @binding(2) var<storage, read_write> keys: array<u32>;
@group(0) @binding(3) var<storage, read_write> counts: array<atomic<u32>, ${SORT_BUCKETS}>;
@group(0) @binding(4) var<storage, read_write> starts: array<atomic<u32>, ${SORT_BUCKETS}>;
@group(0) @binding(5) var<storage, read_write> minmax: array<atomic<u32>, 2>;
@group(0) @binding(6) var<storage, read_write> order: array<u32>;

// order-preserving u32 mapping for IEEE floats (for lock-free min/max)
fn sortable(f: f32) -> u32 {
  let b = bitcast<u32>(f);
  if ((b & 0x80000000u) == 0u) { return b | 0x80000000u; }
  return ~b;
}
fn unsortable(u: u32) -> f32 {
  if ((u & 0x80000000u) != 0u) { return bitcast<f32>(u & 0x7fffffffu); }
  return bitcast<f32>(~u);
}

var<workgroup> wmin: array<u32, ${SORT_WG}>;
var<workgroup> wmax: array<u32, ${SORT_WG}>;

// pass 1: view-space depth per splat + depth range (workgroup-reduced, one
// atomic per workgroup per bound)
@compute @workgroup_size(${SORT_WG})
fn sortDepth(@builtin(global_invocation_id) gid: vec3u,
             @builtin(local_invocation_id) lid: vec3u) {
  let i = gid.x;
  var d = -3.0e38;
  if (i < su.count) {
    let cam = su.view * vec4f(splats[i * 4u].xyz, 1.0);
    d = -cam.z;
    keys[i] = bitcast<u32>(d);
    let s = sortable(d);
    wmin[lid.x] = s;
    wmax[lid.x] = s;
  } else {
    wmin[lid.x] = 0xffffffffu;   // never wins the min
    wmax[lid.x] = 0u;            // never wins the max
  }
  workgroupBarrier();
  var stride = ${SORT_WG / 2}u;
  loop {
    if (stride == 0u) { break; }
    if (lid.x < stride) {
      wmin[lid.x] = min(wmin[lid.x], wmin[lid.x + stride]);
      wmax[lid.x] = max(wmax[lid.x], wmax[lid.x + stride]);
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }
  if (lid.x == 0u) {
    atomicMin(&minmax[0], wmin[0]);
    atomicMax(&minmax[1], wmax[0]);
  }
}

// pass 2: quantize depth to a bucket (farthest = bucket 0) and histogram
@compute @workgroup_size(${SORT_WG})
fn sortHistogram(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= su.count) { return; }
  let d = bitcast<f32>(keys[i]);
  let zmin = unsortable(atomicLoad(&minmax[0]));
  let zmax = unsortable(atomicLoad(&minmax[1]));
  var k = 0u;
  if (zmax > zmin) {
    let t = clamp((zmax - d) / (zmax - zmin), 0.0, 1.0);
    k = u32(t * ${SORT_BUCKETS - 1}.0);
  }
  keys[i] = k;
  atomicAdd(&counts[k], 1u);
}

// pass 3: exclusive prefix sum of the histogram, bucket 0 first, so scattering
// bucket 0 first yields back-to-front order. One workgroup over ${SORT_BUCKETS} buckets.
var<workgroup> chunk: array<u32, ${SORT_WG}>;

@compute @workgroup_size(${SORT_WG})
fn sortScan(@builtin(local_invocation_id) lid: vec3u) {
  let per = ${SORT_BUCKETS / SORT_WG}u;
  let base = lid.x * per;
  var run = 0u;
  for (var k = 0u; k < per; k++) {
    let c = atomicLoad(&counts[base + k]);
    atomicStore(&starts[base + k], run);
    run += c;
  }
  chunk[lid.x] = run;
  workgroupBarrier();
  if (lid.x == 0u) {
    var acc = 0u;
    for (var t = 0u; t < ${SORT_WG}u; t++) {
      let c = chunk[t];
      chunk[t] = acc;
      acc += c;
    }
  }
  workgroupBarrier();
  let off = chunk[lid.x];
  for (var k = 0u; k < per; k++) {
    let v = atomicLoad(&starts[base + k]);
    atomicStore(&starts[base + k], v + off);
  }
}

// pass 4: scatter splat indices back to front (within a bucket the order is
// arbitrary — one bucket spans 1/4096 of the depth range)
@compute @workgroup_size(${SORT_WG})
fn sortScatter(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= su.count) { return; }
  let k = keys[i];
  let p = atomicAdd(&starts[k], 1u);
  order[p] = i;
}
`;


export class WebGPUBackend {
  constructor(canvas) {
    this.name = 'webgpu';
    this.gpuSort = false;
    this.canvas = canvas;
    this.frameCache = new Array(MAX_PROJECTORS).fill(null);
    this.frameGen = new Uint32Array(MAX_PROJECTORS);
    this.frameSize = null;      // [w, h] of the texture array
    this.lineCount = 0;
    this.uniform = new Float32Array(UNIFORM_SIZE / 4);
    this.pendingSort = null;
  }

  async init() {
    if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no WebGPU adapter');
    this.device = await adapter.requestDevice();
    if (!this.device) throw new Error('no WebGPU device');
    this.ctx = this.canvas.getContext('webgpu');
    if (!this.ctx) throw new Error('canvas webgpu context unavailable');
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });
    this.queue = this.device.queue;
    this.module = this.device.createShaderModule({ code: WGSL });
    this.sampler = this.device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

    this.ubo = this.device.createBuffer({ size: UNIFORM_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const layout0 = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d-array' } },
      ],
    });
    this.groupLayouts = [
      layout0,
      this.device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
          { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        ],
      }),
    ];

    const premul = {
      color: {
        srcFactor: 'one', dstFactor: 'one-minus-src-alpha',
        operation: 'add',
      },
      alpha: {
        srcFactor: 'one', dstFactor: 'one-minus-src-alpha',
        operation: 'add',
      },
    };
    this.splatPipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: this.groupLayouts }),
      vertex: { module: this.module, entryPoint: 'vsMain' },
      fragment: { module: this.module, entryPoint: 'fsMain', targets: [{ format: this.format, blend: premul }] },
      primitive: { topology: 'triangle-strip' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });
    this.linePipeline = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.groupLayouts[0]] }),
      vertex: { module: this.module, entryPoint: 'vsLines', buffers: [{
        arrayStride: 28,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x4' },
        ],
      }] },
      fragment: { module: this.module, entryPoint: 'fsLines', targets: [{ format: this.format, blend: premul }] },
      primitive: { topology: 'line-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    this.lineBuf = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.lineGroup = null;
    this.frameGroup = null;
    this.uniformU32 = new Uint32Array(this.uniform.buffer);
    this._resizeDepth(this.canvas.width, this.canvas.height);
    await this._initSort();
    return this;
  }

  /** Compile the GPU sort module; on validation errors keep the CPU worker
   *  sort instead of failing the whole backend. */
  async _initSort() {
    try {
      this.sortModule = this.device.createShaderModule({ code: SORT_WGSL });
      if (this.sortModule.getCompilationInfo) {
        const info = await this.sortModule.getCompilationInfo();
        const errs = info.messages.filter((m) => m.type === 'error');
        if (errs.length) {
          console.warn(`webgpu: sort module invalid (${errs[0].message}), using CPU sort`);
          return;
        }
      }
      this.sortLayout = this.device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ],
      });
      const layout = this.device.createPipelineLayout({ bindGroupLayouts: [this.sortLayout] });
      const mk = (entry) => this.device.createComputePipeline({
        layout,
        compute: { module: this.sortModule, entryPoint: entry },
      });
      this.sortPasses = [
        { pipeline: mk('sortDepth'), workgroups: () => Math.ceil(this.count / SORT_WG) },
        { pipeline: mk('sortHistogram'), workgroups: () => Math.ceil(this.count / SORT_WG) },
        { pipeline: mk('sortScan'), workgroups: () => 1 },
        { pipeline: mk('sortScatter'), workgroups: () => Math.ceil(this.count / SORT_WG) },
      ];
      this.sortUbo = this.device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.sortUniform = new Float32Array(20);
      this.sortUniformU32 = new Uint32Array(this.sortUniform.buffer);
      this.zeroCounts = new Uint32Array(SORT_BUCKETS);
      this.mmInit = new Uint32Array([0xffffffff, 0]);
      this.gpuSort = true;
    } catch (err) {
      console.warn(`webgpu: GPU sort unavailable (${err.message || err}), using CPU sort`);
      this.gpuSort = false;
    }
  }

  _resizeDepth(w, h) {
    w = Math.max(1, w); h = Math.max(1, h);
    if (this.depthTex && (this.depthTex.width !== w || this.depthTex.height !== h)) this.depthTex.destroy();
    if (!this.depthTex || this.depthTex.width !== w || this.depthTex.height !== h) {
      this.depthTex = this.device.createTexture({
        size: [w, h], format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
  }

  /** Upload SoA splat data as a storage buffer of Splat structs. */
  setSplats({ count, centers, cov, colors }) {
    const dev = this.device;
    this.count = count;
    if (this.splatBuf) this.splatBuf.destroy();
    if (this.orderBuf) this.orderBuf.destroy();
    for (const b of [this.keysBuf, this.countsBuf, this.startsBuf, this.mmBuf]) if (b) b.destroy();
    this.splatBuf = this.orderBuf = this.keysBuf = this.countsBuf = this.startsBuf = this.mmBuf = null;
    this.sortGroup = null;
    if (!count) return;
    const data = new Float32Array(count * 16);
    for (let i = 0; i < count; i++) {
      const o = 16 * i;
      data[o] = centers[3 * i]; data[o + 1] = centers[3 * i + 1]; data[o + 2] = centers[3 * i + 2];
      data[o + 4] = cov[6 * i]; data[o + 5] = cov[6 * i + 1]; data[o + 6] = cov[6 * i + 2];
      data[o + 8] = cov[6 * i + 3]; data[o + 9] = cov[6 * i + 4]; data[o + 10] = cov[6 * i + 5];
      data[o + 12] = colors[4 * i] / 255; data[o + 13] = colors[4 * i + 1] / 255;
      data[o + 14] = colors[4 * i + 2] / 255; data[o + 15] = colors[4 * i + 3] / 255;
    }
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.splatBuf = dev.createBuffer({ size: data.byteLength, usage: storage });
    this.queue.writeBuffer(this.splatBuf, 0, data);
    const identity = new Uint32Array(count);
    for (let i = 0; i < count; i++) identity[i] = i;
    this.orderBuf = dev.createBuffer({ size: identity.byteLength, usage: storage });
    this.queue.writeBuffer(this.orderBuf, 0, identity);
    if (this.gpuSort) {
      this.keysBuf = dev.createBuffer({ size: 4 * count, usage: storage });
      this.countsBuf = dev.createBuffer({ size: 4 * SORT_BUCKETS, usage: storage });
      this.startsBuf = dev.createBuffer({ size: 4 * SORT_BUCKETS, usage: storage });
      this.mmBuf = dev.createBuffer({ size: 8, usage: storage });
      this.sortGroup = this.device.createBindGroup({
        layout: this.sortLayout,
        entries: [
          { binding: 0, resource: { buffer: this.sortUbo } },
          { binding: 1, resource: { buffer: this.splatBuf } },
          { binding: 2, resource: { buffer: this.keysBuf } },
          { binding: 3, resource: { buffer: this.countsBuf } },
          { binding: 4, resource: { buffer: this.startsBuf } },
          { binding: 5, resource: { buffer: this.mmBuf } },
          { binding: 6, resource: { buffer: this.orderBuf } },
        ],
      });
    }
    this.splatGroup = this.device.createBindGroup({
      layout: this.groupLayouts[1],
      entries: [
        { binding: 0, resource: { buffer: this.splatBuf } },
        { binding: 1, resource: { buffer: this.orderBuf } },
      ],
    });
  }

  /** New back-to-front order from the CPU sort worker (fallback path). */
  updateOrder(order) {
    if (!this.orderBuf || order.length !== this.count) return;
    this.queue.writeBuffer(this.orderBuf, 0, order);
  }

  /** Ask for a GPU depth sort with this view matrix; the compute passes are
   *  encoded ahead of the next render pass in the same submission, so the
   *  render pass sees a fully sorted order buffer. */
  requestSort(view) {
    if (!this.gpuSort || !this.sortGroup) return;
    this.pendingSort = Float32Array.from(view);
  }

  _encodeSort(enc) {
    const view = this.pendingSort;
    this.pendingSort = null;
    this.sortUniform.set(view, 0);
    this.sortUniformU32[16] = this.count;
    this.queue.writeBuffer(this.sortUbo, 0, this.sortUniform);
    this.queue.writeBuffer(this.countsBuf, 0, this.zeroCounts);
    this.queue.writeBuffer(this.mmBuf, 0, this.mmInit);
    for (const { pipeline, workgroups } of this.sortPasses) {
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.sortGroup);
      pass.dispatchWorkgroups(workgroups(), 1, 1);
      pass.end();
    }
  }

  /** (Re)create the projector texture array at >= (w, h), preserving layers. */
  projectorTex(w, h) {
    if (!this.frameSize || w > this.frameSize[0] || h > this.frameSize[1]) {
      const nw = Math.max(w, this.frameSize ? this.frameSize[0] : 0);
      const nh = Math.max(h, this.frameSize ? this.frameSize[1] : 0);
      if (this.projTex) this.projTex.destroy();
      this.projTex = this.device.createTexture({
        size: [nw, nh, MAX_PROJECTORS], format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.frameSize = [nw, nh];
      for (let s = 0; s < MAX_PROJECTORS; s++) this.writeLayer(s);  // re-upload cached layers
      // both groups bind the texture array: rebuild them against the new one
      this.frameGroup = this._frameGroup();
      if (this.lineBuf) this.lineGroup = this._lineGroup();
    }
    return this.projTex;
  }

  _frameGroup() {
    return this.device.createBindGroup({
      layout: this.groupLayouts[0],
      entries: [
        { binding: 0, resource: { buffer: this.ubo } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.projTex.createView({ dimension: '2d-array' }) },
      ],
    });
  }

  _lineGroup() {
    return this.device.createBindGroup({
      layout: this.groupLayouts[0],
      entries: [
        { binding: 0, resource: { buffer: this.ubo } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.projTex.createView({ dimension: '2d-array' }) },
      ],
    });
  }

  writeLayer(slot) {
    const bm = this.frameCache[slot];
    if (!bm || !this.frameSize || !this.projTex) return;
    this.queue.copyExternalImageToTexture(
      { source: bm },
      { texture: this.projTex, origin: [0, 0, slot] },
      [bm.width, bm.height]);
  }

  /** Store the current frame of camera slot (0..MAX_PROJECTORS-1). */
  uploadFrame(slot, bitmap) {
    if (slot < 0 || slot >= MAX_PROJECTORS) return;
    this.frameGen[slot]++;
    this.frameCache[slot] = bitmap;
    this.projectorTex(bitmap.width, bitmap.height);
    this.writeLayer(slot);
  }

  /** Blank a released slot's layer (stale frames must not leak into the next
   *  camera that takes the slot). Generation-tagged to never overwrite a
   *  newer frame. */
  async clearFrame(slot) {
    if (slot < 0 || slot >= MAX_PROJECTORS) return;
    const gen = ++this.frameGen[slot];
    this.frameCache[slot] = null;
    if (!this.frameSize) return;
    try {
      const bm = await createImageBitmap(new ImageData(this.frameSize[0], this.frameSize[1]));
      if (this.frameGen[slot] !== gen) return;   // a newer frame won the race
      this.frameCache[slot] = bm;
      this.writeLayer(slot);
      this.frameCache[slot] = null;
    } catch { /* best effort */ }
  }

  /** Line-list vertices: [x, y, z, r, g, b, a] * n. */
  setLines(data) {
    if (this.lineBuf) this.lineBuf.destroy();
    this.lineCount = data.length / 7;
    this.lineBuf = this.device.createBuffer({
      size: Math.max(16, data.byteLength),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.queue.writeBuffer(this.lineBuf, 0, data.buffer, data.byteOffset, data.byteLength);
    if (!this.projTex) this.projectorTex(64, 64);
    this.lineGroup = this._lineGroup();
  }

  /** Pack the per-frame uniform block (layout matches struct Uniforms). */
  _writeUniforms(state) {
    const u = this.uniform;
    u.set(state.view, 0);
    u.set(state.proj, 16);
    u[32] = this.canvas.width; u[33] = this.canvas.height;      // viewport
    u[34] = state.focal[0]; u[35] = state.focal[1];             // focal
    u[36] = state.projStrength;                                 // projStrength
    this.uniformU32[37] = MAX_PROJECTORS;                       // projCount (u32)
    const pv = new Float32Array(16 * MAX_PROJECTORS);
    const ps = new Float32Array(4 * MAX_PROJECTORS);
    for (const p of state.projectors) {
      if (p.slot >= MAX_PROJECTORS) continue;
      pv.set(p.mvp, 16 * p.slot);
      const bm = this.frameCache[p.slot];
      if (bm && this.frameSize) {
        ps[4 * p.slot] = bm.width / this.frameSize[0];
        ps[4 * p.slot + 1] = bm.height / this.frameSize[1];
      }
    }
    u.set(pv, 40);    // projView @160B
    u.set(ps, 296);   // projScale @1184B (vec4 per slot)
    this.queue.writeBuffer(this.ubo, 0, u);
  }

  /** Draw one frame. `state`: view/proj (column-major Float32Array(16)),
   *  focal [fx, fy] in pixels, projectors: [{slot, mvp}]. */
  render(state) {
    const w = this.canvas.width, h = this.canvas.height;
    if (!w || !h || !this.ctx) return;
    this._resizeDepth(w, h);
    this._writeUniforms(state);

    const enc = this.device.createCommandEncoder();
    if (this.pendingSort && this.sortGroup) this._encodeSort(enc);
    const pass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.ctx.getCurrentTexture().createView(),
        clearValue: { r: 0.045, g: 0.05, b: 0.075, a: 1.0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: this.depthTex.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    if (!this.frameGroup) this.projectorTex(64, 64);
    if (this.lineCount > 0 && this.lineGroup) {
      pass.setPipeline(this.linePipeline);
      pass.setBindGroup(0, this.lineGroup);
      pass.setVertexBuffer(0, this.lineBuf);
      pass.draw(this.lineCount, 1);
    }
    if (this.count && this.splatGroup) {
      pass.setPipeline(this.splatPipeline);
      pass.setBindGroup(0, this.frameGroup);
      pass.setBindGroup(1, this.splatGroup);
      pass.draw(4, this.count);
    }
    pass.end();
    this.queue.submit([enc.finish()]);
  }

  dispose() {
    for (const b of [this.ubo, this.sortUbo, this.splatBuf, this.orderBuf, this.keysBuf,
      this.countsBuf, this.startsBuf, this.mmBuf, this.lineBuf]) if (b) b.destroy();
    for (const t of [this.projTex, this.depthTex]) if (t) t.destroy();
    this.frameCache.fill(null);
    if (this.device) this.device.destroy?.();
  }
}
