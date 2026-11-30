/** Raw WebGL2 Gaussian-splat backend.
 *
 * Design:
 * - Splat attributes live in square data textures (pos, cov, color); a small
 *   R32UI "order" texture holds the back-to-front index produced by the depth
 *   sort worker. The vertex shader indirections through it with texelFetch, so
 *   re-sorting costs one N*4-byte upload instead of re-uploading attributes.
 * - Splats are EWA-projected 2D Gaussians (3D covariance -> screen space via
 *   the projection Jacobian), drawn as one instanced triangle-strip quad each,
 *   premultiplied-over blended back to front, depth-tested only against the
 *   frustum line geometry (splats never write depth).
 * - Active camera frames go into a 2D texture array (one layer per camera
 *   slot) and are blended into splat colors in the fragment shader
 *   (projective texturing): uv = (projectorMVP * worldPos).xy/w * .5 + .5.
 * - Camera slots are dense: assigned on activation, freed on deactivation,
 *   so scenes with many cameras do not alias two cameras onto one layer.
 */

import { MAX_PROJECTORS } from '../constants.js';

const SPLAT_VERT = /* glsl */`#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec2 aCorner;

uniform highp usampler2D uOrder;
uniform highp sampler2D uPos;     // RGBA32F: xyzw
uniform highp sampler2D uCovA;    // RGB32F: xx, xy, xz
uniform highp sampler2D uCovB;    // RGB32F: yy, yz, zz
uniform sampler2D uCol;          // RGBA8: rgb + opacity
uniform int uTexW;
uniform mat4 uView;
uniform mat4 uProj;
uniform vec2 uViewport;
uniform vec2 uFocal;

flat out vec3 vWorld;
flat out vec4 vColor;
flat out vec3 vConic;
out vec2 vQuad;

const float CUT = 2.0;  // draw quad out to 2 sigma

void main() {
  ivec2 op = ivec2(gl_InstanceID % uTexW, gl_InstanceID / uTexW);
  int id = int(texelFetch(uOrder, op, 0).r);
  ivec2 tp = ivec2(id % uTexW, id / uTexW);
  vec3 center = texelFetch(uPos, tp, 0).xyz;
  vec3 covA = texelFetch(uCovA, tp, 0).xyz;
  vec3 covB = texelFetch(uCovB, tp, 0).xyz;
  vColor = texelFetch(uCol, tp, 0);
  vWorld = center;

  vec4 cam = uView * vec4(center, 1.0);
  float dist = -cam.z;
  vec4 clip = uProj * cam;
  float lim = 1.3 * clip.w;
  if (dist < 0.02 || abs(clip.x) > lim || abs(clip.y) > lim ||
      clip.z < -clip.w || clip.z > clip.w) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);  // clipped away
    return;
  }

  // 3D covariance in camera space
  mat3 Vrk = mat3(covA.x, covA.y, covA.z,
                  covA.y, covB.x, covB.y,
                  covA.z, covB.y, covB.z);
  mat3 Vcam = mat3(uView) * Vrk * transpose(mat3(uView));

  // Jacobian of pixel coords (u right, v down) wrt camera coords (z backwards)
  float iz = 1.0 / dist;
  float iz2 = iz * iz;
  mat3 J = mat3(uFocal.x * iz, 0.0, 0.0,
                0.0, -uFocal.y * iz, 0.0,
                uFocal.x * cam.x * iz2, -uFocal.y * cam.y * iz2, 0.0);
  mat3 S = J * Vcam * transpose(J);

  float sa = S[0][0] + 0.3;   // + low-pass filter for sampling aliasing
  float sb = S[0][1];
  float sc = S[1][1] + 0.3;
  float mid = 0.5 * (sa + sc);
  float rad = length(vec2(sa - mid, sb));
  float l1 = mid + rad;
  float l2 = max(mid - rad, 0.05);
  float theta = 0.5 * atan(sb, sa - sc);
  vec2 e1 = vec2(cos(theta), sin(theta));
  vec2 e2 = vec2(-sin(theta), cos(theta));

  vec2 off = (CUT * sqrt(l1) * aCorner.x) * e1 + (CUT * sqrt(l2) * aCorner.y) * e2;
  vQuad = off;
  vec2 ndc = clip.xy / clip.w + vec2(2.0 * off.x / uViewport.x, -2.0 * off.y / uViewport.y);
  gl_Position = vec4(ndc, clip.z / clip.w, 1.0);

  float det = max(sa * sc - sb * sb, 1e-12);
  vConic = vec3(sc / det, -sb / det, sa / det);
}
`;

const SPLAT_FRAG = /* glsl */`#version 300 es
precision highp float;
flat in vec3 vWorld;
flat in vec4 vColor;
flat in vec3 vConic;
in vec2 vQuad;

uniform mat4 uProjView[${MAX_PROJECTORS}];
uniform vec2 uProjScale[${MAX_PROJECTORS}];
uniform mediump sampler2DArray uProjTex;
uniform float uProjStrength;
uniform int uProjCount;

out vec4 frag;

void main() {
  float p = exp(-0.5 * (vConic.x * vQuad.x * vQuad.x + 2.0 * vConic.y * vQuad.x * vQuad.y
                        + vConic.z * vQuad.y * vQuad.y));
  float alpha = vColor.a * p;
  if (alpha < 0.004) discard;

  vec3 col = vColor.rgb;
  for (int i = 0; i < uProjCount; i++) {
    vec4 clip = uProjView[i] * vec4(vWorld, 1.0);
    if (clip.w <= 0.0) continue;                  // zero matrix = inactive slot
    // NDC y is up, but texture v grows down the frame rows: flip v so the
    // top of the webcam image lands at the top of its projected frustum
    vec2 uv = vec2(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) continue;
    vec4 f = texture(uProjTex, vec3(uv * uProjScale[i], float(i)));
    col = mix(col, f.rgb, uProjStrength * f.a);   // projective texturing
  }
  frag = vec4(col * alpha, alpha);                // premultiplied
}
`;

const LINE_VERT = /* glsl */`#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;
uniform mat4 uView;
uniform mat4 uProj;
out vec4 vCol;
void main() { vCol = aCol; gl_Position = uProj * uView * vec4(aPos, 1.0); }
`;

const LINE_FRAG = /* glsl */`#version 300 es
precision highp float;
in vec4 vCol;
out vec4 frag;
void main() { frag = vec4(vCol.rgb * vCol.a, vCol.a); }
`;


function compile(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh);
    gl.deleteShader(sh);
    throw new Error('shader compile failed: ' + log);
  }
  return sh;
}

function program(gl, vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('program link failed: ' + gl.getProgramInfoLog(p));
  return p;
}


export class WebGL2Backend {
  constructor(canvas) {
    this.name = 'webgl2';
    this.gpuSort = false;
    this.canvas = canvas;
    this.frameCache = new Array(MAX_PROJECTORS).fill(null);
    this.frameGen = new Uint32Array(MAX_PROJECTORS);
    this.frameSize = null;      // [w, h] of the texture array
    this.lineCount = 0;
  }

  async init() {
    const gl = this.canvas.getContext('webgl2',
      { antialias: false, alpha: false, depth: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 is not available');
    this.gl = gl;
    gl.getExtension('EXT_color_buffer_float');  // not required, but harmless

    this.splatProg = program(gl, SPLAT_VERT, SPLAT_FRAG);
    this.lineProg = program(gl, LINE_VERT, LINE_FRAG);
    this.splatU = uniforms(gl, this.splatProg, ['uOrder', 'uPos', 'uCovA', 'uCovB', 'uCol',
      'uTexW', 'uView', 'uProj', 'uViewport', 'uFocal', 'uProjView', 'uProjScale',
      'uProjTex', 'uProjStrength', 'uProjCount']);
    this.lineU = uniforms(gl, this.lineProg, ['uView', 'uProj']);

    // quad corner buffer: triangle strip (-1,-1) (1,-1) (-1,1) (1,1)
    this.quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    this.quadVao = gl.createVertexArray();
    gl.bindVertexArray(this.quadVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.quadBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.lineVao = gl.createVertexArray();
    this.lineBuf = gl.createBuffer();
    return this;
  }

  /** Upload SoA splat data into data textures. */
  setSplats({ count, centers, cov, colors }) {
    const gl = this.gl;
    const tw = Math.max(1, Math.ceil(Math.sqrt(count)));
    const th = Math.max(1, Math.ceil(count / tw));
    this.count = count;
    this.texW = tw;

    const nTex = tw * th;
    const pos = new Float32Array(nTex * 4);
    const covA = new Float32Array(nTex * 3);
    const covB = new Float32Array(nTex * 3);
    for (let i = 0; i < count; i++) {
      pos[4 * i] = centers[3 * i]; pos[4 * i + 1] = centers[3 * i + 1]; pos[4 * i + 2] = centers[3 * i + 2];
      covA[3 * i] = cov[6 * i]; covA[3 * i + 1] = cov[6 * i + 1]; covA[3 * i + 2] = cov[6 * i + 2];
      covB[3 * i] = cov[6 * i + 3]; covB[3 * i + 1] = cov[6 * i + 4]; covB[3 * i + 2] = cov[6 * i + 5];
    }
    const identity = new Uint32Array(nTex);
    for (let i = 0; i < nTex; i++) identity[i] = i;
    // pad the color array to the padded texture size (tw*th can exceed count);
    // a short view makes texImage2D fail and leaves splats sampling an
    // incomplete (opaque black) texture
    const col = new Uint8Array(nTex * 4);
    col.set(colors.subarray(0, Math.min(colors.length, nTex * 4)));

    this.posTex = dataTexture(gl, tw, th, gl.RGBA32F, gl.RGBA, gl.FLOAT, pos);
    this.covATex = dataTexture(gl, tw, th, gl.RGB32F, gl.RGB, gl.FLOAT, covA);
    this.covBTex = dataTexture(gl, tw, th, gl.RGB32F, gl.RGB, gl.FLOAT, covB);
    this.colTex = dataTexture(gl, tw, th, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, col);
    this.orderTex = dataTexture(gl, tw, th, gl.R32UI, gl.RED_INTEGER, gl.UNSIGNED_INT, identity);

    this.orderPad = new Uint32Array(nTex);
    gl.useProgram(this.splatProg);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.orderTex);
    gl.uniform1i(this.splatU.uOrder, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.posTex);
    gl.uniform1i(this.splatU.uPos, 1);
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.covATex);
    gl.uniform1i(this.splatU.uCovA, 2);
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.covBTex);
    gl.uniform1i(this.splatU.uCovB, 3);
    gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, this.colTex);
    gl.uniform1i(this.splatU.uCol, 4);
    gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.projectorTex(64, 64));
    gl.uniform1i(this.splatU.uProjTex, 5);
    gl.uniform1i(this.splatU.uProjCount, MAX_PROJECTORS);
  }

  /** (Re)create the projector texture array at >= (w, h), preserving layers. */
  projectorTex(w, h) {
    if (!this.frameSize || w > this.frameSize[0] || h > this.frameSize[1]) {
      const nw = Math.max(w, this.frameSize ? this.frameSize[0] : 0);
      const nh = Math.max(h, this.frameSize ? this.frameSize[1] : 0);
      const gl = this.gl;
      if (this.projTex) gl.deleteTexture(this.projTex);
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
      gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, nw, nh, MAX_PROJECTORS);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      this.projTex = tex;
      this.frameSize = [nw, nh];
      for (let s = 0; s < MAX_PROJECTORS; s++) this.writeLayer(s);  // re-upload cached layers
    }
    return this.projTex;
  }

  writeLayer(slot) {
    const bm = this.frameCache[slot];
    if (!bm || !this.frameSize) return;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, this.projTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, slot, bm.width, bm.height, 1,
      gl.RGBA, gl.UNSIGNED_BYTE, bm);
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

  /** New back-to-front order from the sort worker. */
  updateOrder(order) {
    const gl = this.gl;
    this.orderPad.set(order);
    gl.bindTexture(gl.TEXTURE_2D, this.orderTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.texW, Math.ceil(this.count / this.texW),
      gl.RED_INTEGER, gl.UNSIGNED_INT, this.orderPad);
  }

  /** Wireframe gizmos: interleaved x,y,z,r,g,b,a line vertices. */
  setLines(data) {
    const gl = this.gl;
    this.lineCount = data.length / 7;
    gl.bindVertexArray(this.lineVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
  }

  /** Draw one frame. `state`: view/proj (column-major Float32Array(16)),
   *  focal [fx, fy] in pixels, projectors: [{slot, mvp, }] (mvp Float32Array(16)). */
  render(state) {
    const gl = this.gl;
    const w = this.canvas.width, h = this.canvas.height;
    if (!w || !h) return;
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.045, 0.05, 0.075, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);

    // frustum lines first (they write depth)
    if (this.lineCount > 0) {
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(this.lineU.uView, false, state.view);
      gl.uniformMatrix4fv(this.lineU.uProj, false, state.proj);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(true);
      gl.bindVertexArray(this.lineVao);
      gl.drawArrays(gl.LINES, 0, this.lineCount);
    }

    if (!this.count) return;
    gl.useProgram(this.splatProg);
    gl.uniformMatrix4fv(this.splatU.uView, false, state.view);
    gl.uniformMatrix4fv(this.splatU.uProj, false, state.proj);
    gl.uniform2f(this.splatU.uViewport, w, h);
    gl.uniform2f(this.splatU.uFocal, state.focal[0], state.focal[1]);
    gl.uniform1i(this.splatU.uTexW, this.texW);
    gl.uniform1f(this.splatU.uProjStrength, state.projStrength);

    const pv = new Float32Array(16 * MAX_PROJECTORS);
    const ps = new Float32Array(2 * MAX_PROJECTORS);
    for (const p of state.projectors) {
      if (p.slot >= MAX_PROJECTORS) continue;
      pv.set(p.mvp, 16 * p.slot);
      const bm = this.frameCache[p.slot];
      if (bm && this.frameSize) {
        ps[2 * p.slot] = bm.width / this.frameSize[0];
        ps[2 * p.slot + 1] = bm.height / this.frameSize[1];
      }
    }
    gl.uniformMatrix4fv(this.splatU.uProjView, false, pv);
    gl.uniform2fv(this.splatU.uProjScale, ps);

    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false);
    gl.bindVertexArray(this.quadVao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);
    gl.bindVertexArray(null);
    gl.depthMask(true);
  }

  dispose() {
    const gl = this.gl;
    for (const t of [this.posTex, this.covATex, this.covBTex, this.colTex, this.orderTex, this.projTex]) {
      if (t) gl.deleteTexture(t);
    }
    for (const b of [this.quadBuf, this.lineBuf]) if (b) gl.deleteBuffer(b);
    for (const p of [this.splatProg, this.lineProg]) if (p) gl.deleteProgram(p);
    for (const v of [this.quadVao, this.lineVao]) if (v) gl.deleteVertexArray(v);
    this.frameCache.fill(null);
  }
}


function uniforms(gl, prog, names) {
  const out = {};
  for (const n of names) out[n] = gl.getUniformLocation(prog, n);
  return out;
}

function dataTexture(gl, w, h, internal, format, type, data) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, data);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}
