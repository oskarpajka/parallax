# Viewer contract

Static web app: `viewer/index.html?scene=<url of scene.json>` (serve repo root with `python -m http.server`).
Use three.js (vendor files under viewer/vendor/ so it works offline) and a Gaussian-splat renderer.

scene.json:
```json
{"name": "Times Square", "splat": "scene.ply",
 "cameras": [{"id": "cam0", "name": "...", "K": [[..]], "R": [[..]], "t": [..], "width": 1280, "height": 720,
              "frame": "frames/cam0.jpg",
              "live": {"type": "mjpeg|hls|snapshot|none", "url": "...", "refresh_s": 5},
              "projector": {"viewMatrix": [16], "projectionMatrix": [16]}}]}
```
Paths are relative to scene.json. Camera convention: OpenCV world->camera (see parallax/types.py).

Required behaviour (tested in tests/test_viewer.py, headless Chromium):
- renders splats into a `<canvas>`; orbit controls around the scene;
- one element per camera with attribute `data-camera-toggle="<id>"`; clicking toggles its `data-active`
  ("true"/"false") and the camera's frustum + projected live frame;
- current frame of each active camera projected onto the scene (projective texture; live feed when available,
  else `frame`);
- sets `window.__parallax = {ready: true, cameras: <n>, splats: <n gaussians>}` once loaded; no page errors.
