"""Viewer first-person start + UI tests (camera thumbnails, live/stale badges,
dense projector slots), mirroring tests/test_viewer.py's site harness.

Asserts the viewer starts at the FIRST webcam's exact viewpoint:
position = -R^T t, orientation from R (all three axes), FOV from intrinsics.
"""
import functools
import http.server
import io
import json
import shutil
import socketserver
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from parallax.splat_io import write_splat_ply
from synth import cameras, render, scene_points

ROOT = Path(__file__).resolve().parents[1]


def _proj(c):
    fx, fy, cx, cy = c.K[0, 0], c.K[1, 1], c.K[0, 2], c.K[1, 2]
    n, f, W, H = 0.05, 1000, c.width, c.height
    flip = np.diag([1, -1, -1, 1.0])
    V = flip @ np.r_[np.c_[c.R, c.t], [[0, 0, 0, 1]]]
    P = np.array([[2 * fx / W, 0, 1 - 2 * cx / W, 0], [0, 2 * fy / H, 2 * cy / H - 1, 0],
                  [0, 0, -(f + n) / (f - n), -2 * f * n / (f - n)], [0, 0, -1, 0]])
    return {"viewMatrix": V.T.ravel().tolist(), "projectionMatrix": P.T.ravel().tolist()}


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    d = tmp_path_factory.mktemp("site")
    shutil.copytree(ROOT / "viewer", d / "viewer")
    s = d / "scene"; (s / "frames").mkdir(parents=True)
    pts = scene_points(20000)
    cams = cameras(3, 320, 240)
    c = cams[1]; uvw = (c.K @ (c.R @ pts.T + c.t[:, None])).T
    uv = np.clip((uvw[:, :2] / uvw[:, 2:]).astype(int), 0, [319, 239]); img = render(c)
    write_splat_ply(s / "scene.ply", pts, img[uv[:, 1], uv[:, 0]] / 255.0, np.full(len(pts), 0.9),
                    np.full((len(pts), 3), 0.03), np.tile([1, 0, 0, 0], (len(pts), 1)))
    live = [
        {"type": "snapshot", "url": "frames/cam0.jpg", "refresh_s": 0.5},   # same-origin -> LIVE
        {"type": "snapshot", "url": "frames/missing.jpg", "refresh_s": 0.5},  # 404 -> STALE
        {"type": "none", "url": None},
    ]
    cj = []
    for i, c in enumerate(cams):
        Image.fromarray(render(c)).save(s / "frames" / f"{c.cam_id}.jpg")
        cj.append({**c.to_json(), "name": c.cam_id, "frame": f"frames/{c.cam_id}.jpg",
                   "live": live[i], "projector": _proj(c)})
    (s / "scene.json").write_text(json.dumps({"name": "synthetic", "splat": "scene.ply", "cameras": cj}))
    H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(d))
    H.log_message = lambda *a: None
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _launch(p):
    exe = "/opt/pw-browsers/chromium" if Path("/opt/pw-browsers/chromium").exists() else None
    return p.chromium.launch(executable_path=exe, args=["--no-sandbox", "--use-gl=swiftshader",
                                                        "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])


def test_starts_at_first_webcam_viewpoint(site):
    from playwright.sync_api import sync_playwright
    cams = cameras(3, 320, 240)
    c0 = cams[0]
    C0 = c0.center
    vfov = 2 * np.degrees(np.arctan(240 / 2 / c0.K[1, 1]))   # viewport 800x600 == frame aspect
    with sync_playwright() as p:
        b = _launch(p)
        pg = b.new_page(viewport={"width": 800, "height": 600})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(site + "/viewer/index.html?scene=../scene/scene.json")
        pg.wait_for_function("window.__parallax && window.__parallax.ready === true", timeout=60000)
        st = pg.evaluate("""() => {
          const a = window.__parallaxApp;
          const m = a.camera.matrixWorld.elements;
          return { pos: a.camera.position.toArray(), fov: a.camera.fov,
                   xAxis: [m[0], m[1], m[2]], yAxis: [m[4], m[5], m[6]], zAxis: [m[8], m[9], m[10]],
                   target: a.controls.target.toArray(), up: a.camera.up.toArray() };
        }""")
        b.close()

    pos = np.array(st["pos"])
    assert np.allclose(pos, C0, atol=1e-9), f"viewer pos {pos} != cam0 center {C0}"
    assert abs(st["fov"] - vfov) < 1e-6, f"fov {st['fov']} != intrinsics vfov {vfov}"
    # orientation: viewer axes in world == cam0 axes (right, up=-row1, back=-row2)
    assert np.allclose(st["xAxis"], c0.R[0], atol=1e-6)
    assert np.allclose(st["yAxis"], -c0.R[1], atol=1e-6)
    assert np.allclose(st["zAxis"], -c0.R[2], atol=1e-6)
    # orbit target sits on the optical axis (orientation preserved while orbiting)
    tgt = np.array(st["target"])
    fwd = c0.R[2]
    to_t = tgt - pos
    assert to_t.dot(fwd) > 0 and abs(np.linalg.norm(to_t - to_t.dot(fwd) * fwd)) < 1e-9
    assert not errors, errors


def test_thumbnails_and_badges(site):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = _launch(p)
        pg = b.new_page(viewport={"width": 800, "height": 600})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(site + "/viewer/index.html?scene=../scene/scene.json")
        pg.wait_for_function("window.__parallax && window.__parallax.ready === true", timeout=60000)
        pg.wait_for_timeout(2500)   # live poll + watchdog tick
        state = pg.evaluate("""() => {
          const out = { thumbs: [], badges: [], toggles: [] };
          for (const img of document.querySelectorAll('.cam-row .thumb')) {
            out.thumbs.push({ img: img.tagName === 'IMG', w: img.naturalWidth });
          }
          for (const b of document.querySelectorAll('.cam-row .badge')) {
            out.badges.push({ hidden: b.hidden, live: b.getAttribute('data-live'), text: b.textContent });
          }
          for (const t of document.querySelectorAll('[data-camera-toggle]')) {
            out.toggles.push(t.getAttribute('data-active'));
          }
          return out;
        }""")
        # toggle cam1 off/on: badge hides while inactive, slot is re-assigned cleanly
        t1 = pg.locator('[data-camera-toggle="cam1"]')
        t1.click(); pg.wait_for_timeout(200)
        off_badge = pg.evaluate("""() => document.querySelectorAll('.cam-row .badge')[1].hidden""")
        t1.click(); pg.wait_for_timeout(500)
        shot = np.array(Image.open(io.BytesIO(pg.screenshot())))
        assert shot[..., :3].std() > 8, "canvas looks blank after re-activation"
        b.close()

    assert not errors, errors
    # one thumbnail per camera, all loaded from the scene's frames/
    assert len(state["thumbs"]) == 3
    for t in state["thumbs"]:
        assert t["img"] and t["w"] > 0, f"thumbnail missing/broken: {t}"
    # cam0 live (same-origin snapshot), cam1 stale (404), cam2 no badge (live: none)
    assert state["badges"][0]["live"] == "live" and state["badges"][0]["text"] == "LIVE"
    assert state["badges"][1]["live"] == "stale" and state["badges"][1]["text"] == "STALE"
    assert state["badges"][2]["hidden"]
    assert off_badge is True
    assert state["toggles"] == ["true", "true", "true"]
