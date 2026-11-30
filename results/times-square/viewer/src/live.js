/** Live camera feeds -> ImageBitmaps for projective texturing.
 *
 * Kinds (scene.json "live": {type, url, refresh_s}):
 * - snapshot: poll a JPEG endpoint every refresh_s seconds.
 * - page: same as snapshot — a URL that returns a still image (e.g. a camera's
 *   public API image endpoint); if it does not decode as an image we fall back
 *   to the static frame.
 * - mjpeg: <img> decodes the multipart stream; we snapshot it periodically
 *   (ImageBitmap from the <img> keeps the canvas free of extra DOM nodes and
 *   works without internal offscreen canvases).
 * - hls: HTMLVideoElement; native HLS on Safari, hls.js (vendored) elsewhere,
 *   frames pulled via requestVideoFrameCallback.
 * - none / missing: fetch the static "frame" image once.
 *
 * The app's live/stale badge reads `wantsLive`, `lastOk` (ms timestamp of the
 * last successfully delivered live frame) and `refreshS`.
 *
 * Cross-origin sources must send CORS headers (textures are read back by the
 * GPU); on any failure we fall back to the static frame.
 */

async function blobToBitmap(blob) {  return createImageBitmap(blob, { premultiplyAlpha: 'none' }); }

async function fetchBitmap(url) {
  const res = await fetch(url, { mode: 'cors', cache: 'no-store' });
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  return blobToBitmap(await res.blob());
}

function loadHlsScript() {
  if (self.Hls) return Promise.resolve(self.Hls);
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = new URL('../vendor/hls.light.min.js', import.meta.url).href;
    s.onload = () => self.Hls ? resolve(self.Hls) : reject(new Error('hls.js failed to define Hls'));
    s.onerror = () => reject(new Error('failed to load hls.js'));
    document.head.appendChild(s);
  });
}


export class LiveFeed {
  /** onFrame(ImageBitmap) is called whenever a new frame is available. */
  constructor(cam, sceneUrl, onFrame, onError) {
    this.cam = cam;
    this.onFrame = onFrame;
    this.onError = onError;
    const base = new URL('./', sceneUrl);  // scene.json's directory
    this.resolve = (p) => new URL(p, base).href;
    this.timers = [];
    this.stopped = false;
    this.video = null;
    this.img = null;
    const live = cam.live && cam.live.type !== 'none' ? cam.live : null;
    this.wantsLive = Boolean(live && live.url);
    this.refreshS = (live && live.refresh_s) || 5;
    this.lastOk = 0;            // performance.now() of the last live frame
    this.failures = 0;           // consecutive live failures (poll back-off)
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.stopped = false;
    const live = this.cam.live && this.cam.live.type !== 'none' ? this.cam.live : null;
    if (!live || !live.url) {
      this.fetchStatic();
    } else if (live.type === 'snapshot' || live.type === 'page') {
      this.pollSnapshots(live.url, live.refresh_s);
    } else if (live.type === 'mjpeg') {
      this.streamMjpeg(live.url, live.refresh_s);
    } else if (live.type === 'hls') {
      this.playHls(live.url);
    } else {
      this.warn(`unknown live type "${live.type}", using static frame`);
      this.fetchStatic();
    }
  }

  stop() {
    this.stopped = true;
    this.running = false;
    for (const t of this.timers) clearInterval(t);
    this.timers = [];
    if (this.video) {
      this.video.src = '';
      this.video.load?.();
      this.video = null;
    }
    if (this.img) { this.img.src = ''; this.img = null; }
  }

  warn(msg) {
    if (this.onError) this.onError(new Error(`${this.cam.id}: ${msg}`));
  }

  async emit(bitmap, fromLive) {
    if (this.stopped || !bitmap) return;
    try {
      await this.onFrame(bitmap);
      if (fromLive) { this.lastOk = performance.now(); this.failures = 0; }
    } catch (e) { this.warn(String(e.message || e)); }
  }

  /** A live fetch failed: after 3 consecutive failures stop polling (the
   *  badge flips to STALE) and project the static frame if we have one. */
  liveFailed(what, e) {
    this.warn(`${what}: ${e.message || e}`);
    this.failures++;
    if (this.failures >= 3) {
      for (const t of this.timers) clearInterval(t);
      this.timers = [];
      this.fetchStatic();
    }
  }

  async fetchStatic() {
    if (!this.cam.frame) return;
    try { await this.emit(await fetchBitmap(this.resolve(this.cam.frame))); }
    catch (e) { this.warn(`static frame: ${e.message || e}`); }
  }

  pollSnapshots(url, refreshS) {
    const tick = async () => {
      try { await this.emit(await fetchBitmap(this.resolve(url)), true); }
      catch (e) { this.liveFailed('snapshot', e); }
    };
    tick();
    this.timers.push(setInterval(tick, Math.max(0.5, refreshS || 5) * 1000));
  }

  streamMjpeg(url, refreshS) {
    const img = new Image();
    this.img = img;
    img.crossOrigin = 'anonymous';
    img.decoding = 'async';
    img.onerror = () => { this.liveFailed('mjpeg stream', new Error('stream error')); this.fetchStatic(); };
    img.src = this.resolve(url);
    const periodMs = Math.max(0.2, refreshS || 1) * 1000;
    this.timers.push(setInterval(async () => {
      if (!img.complete || img.naturalWidth === 0) return;
      try { await this.emit(await createImageBitmap(img), true); }
      catch (e) { this.liveFailed('mjpeg capture', e); }
    }, periodMs));
  }

  async playHls(url) {
    const video = document.createElement('video');
    this.video = video;
    video.muted = true;
    video.playsInline = true;
    video.crossOrigin = 'anonymous';
    video.autoplay = true;
    video.style.display = 'none';
    document.body.appendChild(video);

    const abs = this.resolve(url);
    let hls = null;
    try {
      if (video.canPlayType('application/vnd.apple.mpegurl')) {
        video.src = abs;
      } else {
        const Hls = await loadHlsScript();
        hls = new Hls({ enableWorker: true, lowLatencyMode: true });
        hls.loadSource(abs);
        hls.attachMedia(video);
        hls.on(Hls.Events.ERROR, (_e, data) => {
          if (data.fatal) { this.warn(`hls: ${data.details}`); this.stop(); this.fetchStatic(); }
        });
      }
      await video.play().catch(() => {});  // autoplay may need a user gesture; frames arrive anyway
    } catch (e) {
      this.warn(`hls setup: ${e.message || e}`);
      if (hls) hls.destroy();
      this.fetchStatic();
      return;
    }

    const pump = async () => {
      if (this.stopped || video.readyState < 2) return;
      try { await this.emit(await createImageBitmap(video), true); }
      catch (e) { this.warn(`hls frame: ${e.message || e}`); }
    };
    if (video.requestVideoFrameCallback) {
      const loop = () => { pump(); if (!this.stopped) video.requestVideoFrameCallback(loop); };
      video.requestVideoFrameCallback(loop);
    } else {
      this.timers.push(setInterval(pump, 200));
    }
  }
}
