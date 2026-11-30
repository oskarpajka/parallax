/** parallax viewer application.
 *
 * Wires together: scene.json loading, the splat PLY worker (fetch + parse, and
 * CPU depth sort when the backend cannot sort), a WebGPU/WebGL2 splat backend,
 * three.js orbit controls, the camera panel (thumbnails, live/stale badges,
 * data-camera-toggle elements), per-camera frustum gizmos and projective
 * live-frame texturing, plus dynamic-resolution LOD.
 *
 * Initial view: the first posed webcam's exact viewpoint (position and
 * orientation from its K/R/t) with the FOV derived from its intrinsics, so the
 * first frame reproduces what that webcam sees. Orbit target: the robust
 * (percentile) splat bbox center projected onto the webcam's optical axis.
 */
import * as THREE from 'three';
import { OrbitControls } from '../vendor/OrbitControls.js';
import { createBackend } from './backends/index.js';
import { LiveFeed } from './live.js';
import { cameraMvp, cameraCenter, frustumLines, CAM_COLORS } from './cameras.js';
import { camToWorld, viewerFovDeg, frustumLength } from './cam_math.js';
import { MAX_PROJECTORS, PROJ_STRENGTH } from './constants.js';

const FALLBACK_FOV_DEG = 50;
const SORT_EPS = 1e-4;

export class App {
  constructor({ canvas, sceneUrl, backendName }) {
    this.canvas = canvas;
    this.sceneUrl = sceneUrl;
    this.backendName = backendName;
    this.active = new Set();        // indices of active cameras
    this.feeds = new Map();         // camera index -> LiveFeed
    this.slotOf = new Map();        // camera index -> projector slot
    this.freeSlots = [];            // unassigned projector slots
    this.projectors = [];           // [{slot, mvp}] for active cameras
    this.badges = [];               // badge element per camera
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
    this.freeSlots = Array.from({ length: MAX_PROJECTORS }, (_, s) => MAX_PROJECTORS - 1 - s);
    this.setupScene();
    this.buildPanel();
    // live/stale watchdog: a configured live feed that has not delivered a
    // frame within ~2.5 refresh periods flips its badge to STALE
    this.watchdog = setInterval(() => this.updateBadges(), 1000);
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
    this.camera = new THREE.PerspectiveCamera(FALLBACK_FOV_DEG, b.width / Math.max(1, b.height), 0.1, 100);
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
    this.sceneRadius = radius;

    const b = this.canvas.getBoundingClientRect();
    const viewerAspect = b.width / Math.max(1, b.height);
    const first = this.cameras.find((c) => c.hasKrt && c.center);
    if (first) {
      this.frameFromWebcam(first, viewerAspect);
    } else {
      this.frameFromBBox(radius);
    }

    this.camera.near = Math.max(radius / 1000, 0.001);
    this.camera.far = Math.max(radius * 100, 10);
    this.camera.updateProjectionMatrix();
    this.controls.minDistance = Math.max(this.camera.near * 4, radius / 2000);
    this.controls.maxDistance = radius * 20 + 1;
    this.controls.update();

    // frustum gizmo lengths: robust (median) splat distance, clamped to the
    // scene scale so far-away webcams do not shoot pyramids through everything
    this.camDist = this.cameras.map((c) => frustumLength(data.centers, c.center, radius));
    this.backend.setSplats(data);
    this.updateLines();
    this.updateStats();
    this.ready = true;
  }

  /** Start exactly at a webcam's viewpoint: position + orientation from its
   *  K/R/t, FOV from its intrinsics (widened only if the viewer window is
   *  narrower than the frame, so the full frame stays visible). Orbit target
   *  is the robust bbox center projected onto the optical axis — this keeps
   *  the webcam's exact orientation while giving orbit a sensible pivot. */
  frameFromWebcam(cam, viewerAspect) {
    const { rot, center } = camToWorld(cam);
    this.camera.position.set(center[0], center[1], center[2]);
    const m = new THREE.Matrix4().set(
      rot[0], rot[1], rot[2], 0,
      rot[3], rot[4], rot[5], 0,
      rot[6], rot[7], rot[8], 0,
      0, 0, 0, 1);
    this.camera.quaternion.setFromRotationMatrix(m);
    this.camera.up.set(rot[1], rot[4], rot[7]).normalize();  // webcam-up becomes orbit up
    const fov = viewerFovDeg(cam.K, cam.width, cam.height, viewerAspect);
    if (isFinite(fov) && fov > 1 && fov < 175) {
      this.camera.fov = fov;
      this.camera.updateProjectionMatrix();
    }
    // viewer looks along -z; in world that is -(column 2 of M)
    const forward = new THREE.Vector3(-rot[2], -rot[5], -rot[8]);
    let along = this.sceneCenter.clone().sub(this.camera.position).dot(forward);
    if (!(along > this.sceneRadius * 0.05)) along = this.sceneRadius;  // pose looks away from the scene
    along = THREE.MathUtils.clamp(along, this.sceneRadius * 0.2, this.sceneRadius * 10);
    this.controls.target.copy(this.camera.position).addScaledVector(forward, along);
  }

  /** No usable webcam pose: frame the robust bbox from a fixed direction,
   *  with the thinnest bounds axis as up (gauge-free reconstructions). */
  frameFromBBox(radius) {
    const ext = [0, 1, 2].map((i) => this.splatData.bounds.max[i] - this.splatData.bounds.min[i]);
    const upAxis = ext[1] <= ext[0] && ext[1] <= ext[2] ? 1 : (ext[0] < ext[2] ? 0 : 2);
    this.camera.up.set(upAxis === 0 ? 1 : 0, upAxis === 1 ? 1 : 0, upAxis === 2 ? 1 : 0);
    const fitDist = (radius / Math.tan(THREE.MathUtils.degToRad(this.camera.fov) / 2)) * 1.12;
    const dir = new THREE.Vector3(1, 0.55, 1).normalize();
    this.camera.position.copy(this.sceneCenter).addScaledVector(dir, Math.max(fitDist, 1e-3));
    this.controls.target.copy(this.sceneCenter);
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
    this.badges = [];
    this.cameras.forEach((cam, i) => {
      const row = document.createElement('div');
      row.className = 'cam-row';
      row.title = cam.name || cam.id;
      const color = CAM_COLORS[i % CAM_COLORS.length];
      const rgb = color.map((c) => Math.round(c * 255)).join(',');
      const thumbSrc = cam.frame ? new URL(cam.frame, this.sceneUrl).href : null;
      row.innerHTML = `
        ${thumbSrc
          ? `<img class="thumb" alt="" loading="lazy" decoding="async" src="${escapeHtml(thumbSrc)}">`
          : '<div class="thumb thumb-empty"></div>'}
        <span class="cam-meta">
          <span class="cam-name">${escapeHtml(cam.name || cam.id)}</span>
          <span class="badge" data-live-badge hidden></span>
        </span>
        <span class="dot" style="background:rgb(${rgb})"></span>`;
      const thumb = row.querySelector('.thumb');
      if (thumbSrc && thumb) thumb.addEventListener('error', () => thumb.classList.add('thumb-broken'));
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
      toggle.addEventListener('click', (e) => { e.stopPropagation(); activate(); });
      toggle.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); activate(); }
      });
      row.addEventListener('click', activate);   // the whole row toggles too
      row.append(toggle);
      this.badges.push(row.querySelector('[data-live-badge]'));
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
      const slot = this.assignSlot(i);
      if (slot >= 0 && !this.feeds.has(i)) {
        const feed = new LiveFeed(cam, this.sceneUrl,
          (bitmap) => this.backend.uploadFrame(slot, bitmap),
          (err) => console.warn(err.message));
        this.feeds.set(i, feed);
      }
      if (this.feeds.has(i)) this.feeds.get(i).start();
    } else {
      this.active.delete(i);
      this.releaseSlot(i);
      const feed = this.feeds.get(i);
      if (feed) { feed.stop(); this.feeds.delete(i); }
    }
    this.rebuildProjectors();
    this.updateLines();
    this.updateBadge(i);
    this.updateStats();
  }

  /** Projector slots are dense (assigned on activation, freed on
   *  deactivation) so scenes with many cameras do not alias camera i and
   *  i + MAX_PROJECTORS onto the same texture layer. */
  assignSlot(i) {
    if (this.slotOf.has(i)) return this.slotOf.get(i);
    if (!this.freeSlots.length) return -1;
    const slot = this.freeSlots.pop();
    this.slotOf.set(i, slot);
    return slot;
  }

  releaseSlot(i) {
    const slot = this.slotOf.get(i);
    if (slot === undefined) return;
    this.slotOf.delete(i);
    this.freeSlots.push(slot);
    if (this.backend) this.backend.clearFrame(slot);
  }

  rebuildProjectors() {
    this.projectors = [];
    for (const i of this.active) {
      const cam = this.cameras[i];
      const slot = this.slotOf.get(i);
      if (!cam.mvp || slot === undefined) continue;
      this.projectors.push({ slot, mvp: cam.mvp });
    }
  }

  // ------------------------------------------------------------- live badges

  /** Badge state per camera: 'live' (frame fresher than ~2.5 refresh
   *  periods), 'stale' (live configured but not delivering — the static frame
   *  is being projected), or hidden (no live source / inactive). */
  updateBadge(i) {
    const el = this.badges[i];
    if (!el) return;
    const cam = this.cameras[i];
    const feed = this.feeds.get(i);
    const wantsLive = Boolean(this.active.has(i) && feed && feed.wantsLive);
    if (!wantsLive) { el.hidden = true; el.removeAttribute('data-live'); return; }
    const limit = Math.max(2.5 * (feed.refreshS || 5) * 1000, 8000);
    const fresh = feed.lastOk > 0 && performance.now() - feed.lastOk <= limit;
    el.hidden = false;
    el.setAttribute('data-live', fresh ? 'live' : 'stale');
    el.textContent = fresh ? 'LIVE' : 'STALE';
  }

  updateBadges() {
    for (const i of this.active) this.updateBadge(i);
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
      `${this.backend && this.backend.gpuSort ? 'gpu sort' : 'cpu sort'} · ` +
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
      this.lastSortedView = Float32Array.from(view);
      if (this.backend.gpuSort) {
        // GPU counting sort: encoded into this frame's command stream
        this.backend.requestSort(view);
      } else {
        this.sortPending = true;
        const msg = { type: 'sort', id: (this.sortId = (this.sortId || 0) + 1), view };
        const transfer = [];
        if (this.returnOrder) { msg.order = this.returnOrder; this.returnOrder = null; transfer.push(msg.order.buffer); }
        this.worker.postMessage(msg, transfer);
      }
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
  cam.hasKrt = Boolean(c.K && c.R && c.t);
  cam.hasPose = Boolean(cam.hasKrt || (c.projector && c.projector.viewMatrix));
  try {
    cam.mvp = cam.hasPose ? cameraMvp(cam) : null;
    cam.center = cam.hasKrt ? cameraCenter(cam).toArray() : null;
  } catch (e) {
    console.warn(`camera ${c.id}: bad pose (${e.message})`);
    cam.mvp = null;
    cam.center = null;
    cam.hasPose = false;
    cam.hasKrt = false;
  }
  return cam;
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
