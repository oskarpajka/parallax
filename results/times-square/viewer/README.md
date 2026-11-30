# Viewer contract

Static web app: `viewer/index.html?scene=<url of scene.json>` (serve repo root with `python -m http.server`).
Use three.js (vendor files under viewer/vendor/ so it works offline) and a Gaussian-splat renderer.

scene.json:
```json
{"name": "Times Square", "splat": "scene.ply",
 "cameras": [{"id": "cam0", "name": "...", "K": [[..]], "R": [[..]], "t": [..], "width": 1280, "height": 720,
              "frame": "frames/cam0.jpg",
              "live": {"type": "mjpeg|hls|snapshot|page|none", "url": "...", "refresh_s": 5},
              "projector": {"viewMatrix": [16], "projectionMatrix": [16]}}]}
```
Paths are relative to scene.json. Camera convention: OpenCV world->camera (see parallax/types.py).
`live.type = "page"` is treated like `snapshot`: the url is polled as a still image (e.g. a camera's
public API image endpoint); if it does not decode as an image the viewer falls back to `frame`.

Required behaviour (tested in tests/test_viewer.py, headless Chromium):
- renders splats into a `<canvas>`; orbit controls around the scene;
- one element per camera with attribute `data-camera-toggle="<id>"`; clicking toggles its `data-active`
  ("true"/"false") and the camera's frustum + projected live frame;
- current frame of each active camera projected onto the scene (projective texture; live feed when available,
  else `frame`);
- sets `window.__parallax = {ready: true, cameras: <n>, splats: <n gaussians>}` once loaded; no page errors.

Initial view: the first camera with K/R/t gives the exact starting viewpoint — position -R^T t,
orientation from R, FOV from the intrinsics (vfov = 2*atan(H/2fy), widened only if the viewer window is
narrower than the frame so the horizontal FOV is preserved). The orbit target is the robust
(1st/99th-percentile) splat bbox center projected onto that camera's optical axis, so the first frame
reproduces what the webcam sees and orbiting starts around the scene. Without a posed camera the viewer
frames the percentile bbox from a fixed direction. Frustum gizmos are cut at the median splat distance,
clamped to [0.35, 2.5]x the scene radius.

Rendering: WebGPU when available (GPU depth sort — a 4096-bucket counting sort by view-space depth run
as compute passes in the same command stream as the render pass; sized for ~1M splats at 60 fps on an
RTX 3060 Ti), raw WebGL2 as fallback (depth sort in a shared Web Worker, O(N) counting sort). If the
sort shaders fail to validate, WebGPU silently falls back to the worker sort. Camera frames go into a
2D texture array with dense slots (assigned on activation, freed on deactivation, max 16 active
projectors); released slots are blanked so stale frames never leak between cameras.

UI: the camera panel shows a thumbnail (the camera's `frame`), a LIVE badge (a live frame fresher than
~2.5 refresh periods) or STALE badge (live configured but not delivering; the static frame is projected),
and the toggle switch. Clicking anywhere on a row toggles the camera. Dynamic resolution LOD keeps
laptops/phones interactive (render scale 0.5..1).
