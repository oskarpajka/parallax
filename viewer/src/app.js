/** parallax viewer application.
 *
 * Wires together: scene.json loading, the splat PLY worker (fetch + parse +
 * depth sort), a WebGPU/WebGL2 splat backend, three.js orbit controls, the
 * camera panel (data-camera-toggle elements), per-camera frustum gizmos and
 * projective live-frame texturing, plus dynamic-resolution LOD.
 */
import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { createBackend } from './backends/index.js';
import { LiveFeed } from './live.js';
import { cameraMvp, cameraCenter, frustumLines, CAM_COLORS } from './cameras.js';
import { MAX_PROJECTORS, PROJ_STRENGTH } from './constants.js';

const FOV_DEG = 50;
const SORT_EPS = 1e-4;

export class App {
  constructor({ canvas, sceneUrl, backendName }) {
    this.canvas = canvas;
    this.sceneUrl = sceneUrl;
    this.backendName = backendName;
    this.active = new Set();        // indices of active cameras
    this.feeds = new Map();         // camera index -> LiveFeed
    this.projectors = [];           // [{slot, mvp}] for active cameras
    this.sortPending = false;
    this.returnOrder = null;        // ping-pong buffer owned by the main thread between sorts
    this.lastSortedView = null;
    this.quality = 1;               // dynamic resolution scale
    this.frameEma = 16;
    this.frameCount = 0;
    this.fps = 0;
    this.ready = false;
    this.parallaxSet = false;
  }

  async start() {
    this.scene = await this.fetchJson(this.sceneUrl);
    this.cameras = (this.scene.cameras || []).map(normalizeCamera);
    this.backend = await createBackend(this.canvas, this.backendName);
    this.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = (e) => this.onWorkerMessage(e.data);
    this.setupScene();
    this.buildPanel();
    this.worker.postMessage({
      type: 'load',
      url: new URL(this.scene.splat, this.sceneUrl).href,
    });
    this.loop = this.loop.bind(this);
    requestAnimationFrame(this.loop);
  }

  async fetchJson(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
    return res.json();
  }

  // ---------------------------------------------------------------- scene setup

  setupScene() {
    const b = this.canvas.getBoundingClientRect();
    this.camera = new THREE.PerspectiveCamera(FOV_DEG, b.width / Math.max(1, b.height), 0.1, 100);
    this.camera.up.set(0, 1, 0);
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.screenSpacePanning = true;
    this.onResize();
    window.addEventListener('resize', () => this.onResize());
  }

  onSplats(data) {
    this.splatData = data;
    this.splatCount = data.count;
    const { center, radius } = data.bounds;
    this.sceneCenter = new THREE.Vector3(...center);

    // y is up for synthetic scenes; for gauge-free real reconstructions pick
    // the thinnest bounds axis as up so orbiting feels natural either way
    const ext = [0, 1, 2].map((i) => data.bounds.max[i] - data.bounds.min[i]);
    const upAxis = ext[1] <= ext[0] && ext[1] <= ext[2] ? 1 : (ext[0] < ext[2] ? 0 : 2);
    this.camera.up.set(upAxis === 0 ? 1 : 0, upAxis === 1 ? 1 : 0, upAxis === 2 ? 1 : 0);

    // frame the scene: stand at the first webcam's viewpoint (from its K/R/t)
    // and pull back just enough for the robust splat bbox to fit the view
    const fitDist = (radius / Math.tan(THREE.MathUtils.degToRad(FOV_DEG) / 2)) * 1.12;
    const first = this.cameras.find((c) => c.hasPose && c.center);
    if (first) {
      const pos = new THREE.Vector3(first.center[0], first.center[1], first.center[2]);
      const dir = this.sceneCenter.clone().sub(pos);
      const d = dir.length();
      if (d > 1e-9) {
        dir.divideScalar(d);
        this.camera.position.copy(pos).addScaledVector(dir, Math.max(0, fitDist - d));
      } else {
        this.camera.position.copy(this.sceneCenter).addScaledVector(new THREE.Vector3(1, 0.55, 1).normalize(),
          Math.max(fitDist, 1e-3));
      }
    } else {
      const dir = new THREE.Vector3(1, 0.55, 1).normalize();
      this.camera.position.copy(this.sceneCenter).addScaledVector(dir, Math.max(fitDist, 1e-3));
    }
    this.controls.target.copy(this.sceneCenter);
    this.controls.update();

    this.camera.near = Math.max(radius / 500, 0.005);
    this.camera.far = Math.max(radius * 60, 100);
    this.camera.updateProjectionMatrix();
    this.controls.minDistance = this.camera.near * 20;
    this.controls.maxDistance = radius * 20 + 1;

    this.camDist = this.cameras.map((c) => medianDistance(data.centers, c.center));
    this.backend.setSplats(data);
    this.updateLines();
    this.updateStats();
    this.ready = true;
  }

  onWorkerMessage(msg) {
    if (msg.type === 'splats') {
      this.onSplats(msg);
    } else if (msg.type === 'order') {
      this.sortPending = false;
      if (this.backend) this.backend.updateOrder(msg.order);
      this.returnOrder = msg.order;   // hand the buffer back with the next sort
    } else if (msg.type === 'error') {
      this.showError('splat worker: ' + msg.message);
    }
  }

  onResize() {
    const b = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2) * this.quality;
    const w = Math.max(1, Math.floor(b.width * dpr));
    const h = Math.max(1, Math.floor(b.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    if (this.camera) {
      this.camera.aspect = b.width / Math.max(1, b.height);
      this.camera.updateProjectionMatrix();
    }
  }

  // ------------------------------------------------------------------- UI panel

  buildPanel() {
    document.getElementById('sceneName').textContent = this.scene.name || 'scene';
    const list = document.getElementById('camList');
    list.textContent = '';
    this.cameras.forEach((cam, i) => {
      const row = document.createElement('div');
      row.className = 'cam-row';
      const color = CAM_COLORS[i % CAM_COLORS.length];
      row.innerHTML = `
        <span class="dot" style="background:rgb(${color.map(c => Math.round(c * 255)).join(',')})"></span>
        <span class="cam-name">${escapeHtml(cam.name || cam.id)}</span>`;
      const toggle = document.createElement('div');
      toggle.className = 'toggle';
      toggle.id = `toggle-${i}`;
      toggle.setAttribute('data-camera-toggle', cam.id);
      toggle.setAttribute('data-active', 'false');
      toggle.setAttribute('role', 'switch');
      toggle.setAttribute('aria-checked', 'false');
      toggle.setAttribute('aria-label', `toggle camera ${cam.name || cam.id}`);
      toggle.tabIndex = 0;
      toggle.append(makeKnob());
      const activate = () => this.setActive(i, !this.active.has(i));
      toggle.addEventListener('click', activate);
      toggle.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); activate(); }
      });
      row.append(toggle);
      list.append(row);
    });
    // webcams' projected frames are ON by default
    this.cameras.forEach((_, i) => this.setActive(i, true));
    this.updateStats();
  }

  setActive(i, active) {
    const cam = this.cameras[i];
    if (!cam) return;
    const toggle = document.querySelector(`[data-camera-toggle="${CSS.escape(cam.id)}"]`);
    if (toggle) {
      toggle.setAttribute('data-active', active ? 'true' : 'false');
      toggle.setAttribute('aria-checked', active ? 'true' : 'false');
    }
    if (active) {
      this.active.add(i);
      if (!this.feeds.has(i)) {
        const slot = i % MAX_PROJECTORS;
        const feed = new LiveFeed(cam, this.sceneUrl,
          (bitmap) => this.backend.uploadFrame(slot, bitmap),
          (err) => console.warn(err.message));
        this.feeds.set(i, feed);
        feed.start();
      } else {
        this.feeds.get(i).start();
      }
    } else {
      this.active.delete(i);
      const feed = this.feeds.get(i);
      if (feed) feed.stop();
    }
    this.rebuildProjectors();
    this.updateLines();
    this.updateStats();
  }

  rebuildProjectors() {
    this.projectors = [];
    for (const i of this.active) {
      const cam = this.cameras[i];
      if (!cam.mvp) continue;
      this.projectors.push({ slot: i % MAX_PROJECTORS, mvp: cam.mvp });
    }
  }

  updateLines() {
    if (!this.backend) return;
    const parts = [];
    for (const i of this.active) {
      const cam = this.cameras[i];
      if (!cam.hasPose) continue;
      parts.push(frustumLines(cam, this.camDist ? this.camDist[i] : 4,
        CAM_COLORS[i % CAM_COLORS.length]));
    }
    if (parts.length === 0) {
      this.backend.setLines(new Float32Array(0));
    } else {
      const total = parts.reduce((n, p) => n + p.length, 0);
      const merged = new Float32Array(total);
      let o = 0;
      for (const p of parts) { merged.set(p, o); o += p.length; }
      this.backend.setLines(merged);
    }
  }

  updateStats() {
    const el = document.getElementById('stats');
    if (el) el.textContent =
      `${this.backend ? this.backend.name : '...'} · ${this.splatCount || 0} splats · ` +
      `${this.active.size} live · ${this.fps ? Math.round(this.fps) : 0} fps`;
  }

  // -------------------------------------------------------------- render loop

  loop(now) {
    requestAnimationFrame(this.loop);
    const dt = this.lastTime ? now - this.lastTime : 16;
    this.lastTime = now;
    this.frameEma = this.frameEma * 0.9 + Math.min(dt, 100) * 0.1;
    this.frameCount++;
    this.fps = 1000 / Math.max(this.frameEma, 1e-6);
    if (this.frameCount % 30 === 0) {
      this.adjustQuality();
      this.updateStats();
    }

    this.controls.update();
    this.camera.updateMatrixWorld();
    const view = this.camera.matrixWorldInverse.elements;
    const proj = this.camera.projectionMatrix.elements;
    const w = this.canvas.width, h = this.canvas.height;

    if (this.ready && !this.sortPending && this.shouldSort(view)) {
      this.sortPending = true;
      this.lastSortedView = Float32Array.from(view);
      const msg = { type: 'sort', id: (this.sortId = (this.sortId || 0) + 1), view };
      const transfer = [];
      if (this.returnOrder) { msg.order = this.returnOrder; this.returnOrder = null; transfer.push(msg.order.buffer); }
      this.worker.postMessage(msg, transfer);
    }

    if (this.backend) {
      this.backend.render({
        view, proj, splatCount: this.splatCount || 0,
        focal: [proj[0] * w / 2, proj[5] * h / 2],
        projectors: this.projectors,
        projStrength: PROJ_STRENGTH,
      });
    }

    if (this.ready && !this.parallaxSet) {
      this.parallaxSet = true;
      window.__parallax = {
        ready: true,
        cameras: this.cameras.length,
        splats: this.splatCount,
      };
    }
  }

  shouldSort(view) {
    if (!this.lastSortedView) return true;
    let diff = 0;
    for (let i = 0; i < 16; i++) diff += Math.abs(view[i] - this.lastSortedView[i]);
    return diff > SORT_EPS;
  }

  /** Graceful LOD: scale render resolution down when frame time rises, back
   *  up when there is headroom (keeps laptops/phones interactive). */
  adjustQuality() {
    const maxQuality = 1;
    if (this.fps < 40 && this.quality > 0.5) this.quality = Math.max(0.5, this.quality * 0.85);
    else if (this.fps > 57 && this.quality < maxQuality) this.quality = Math.min(1, this.quality * 1.06);
    else return;
    this.onResize();
  }

  showError(msg) {
    const el = document.getElementById('error');
    if (el) { el.hidden = false; el.textContent = msg; }
    console.error(msg);
  }
}


/** scene.json camera -> viewer camera (mvp precomputed, center, pose flags). */
function normalizeCamera(c, i) {
  const cam = { ...c };
  cam.hasPose = Boolean((c.K && c.R && c.t) || (c.projector && c.projector.viewMatrix));
  try {
    cam.mvp = cam.hasPose ? cameraMvp(cam) : null;
    cam.center = (c.K && c.R && c.t) ? cameraCenter(cam).toArray() : null;
  } catch (e) {
    console.warn(`camera ${c.id}: bad pose (${e.message})`);
    cam.mvp = null;
    cam.center = null;
    cam.hasPose = false;
  }
  return cam;
}

function medianDistance(centers, point) {
  if (!point) return 4;
  const n = centers.length / 3;
  const stride = Math.max(1, Math.floor(n / 4096));
  const ds = [];
  for (let i = 0; i < n; i += stride) {
    const dx = centers[3 * i] - point[0], dy = centers[3 * i + 1] - point[1], dz = centers[3 * i + 2] - point[2];
    ds.push(dx * dx + dy * dy + dz * dz);
  }
  ds.sort((a, b) => a - b);
  return Math.sqrt(ds[ds.length >> 1] || 1);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function makeKnob() {
  const knob = document.createElement('div');
  knob.className = 'knob';
  return knob;
}
