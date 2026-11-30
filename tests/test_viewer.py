import functools, http.server, json, shutil, socketserver, threading
from pathlib import Path
import numpy as np, pytest
from PIL import Image
from parallax.splat_io import write_splat_ply
from synth import cameras, render, scene_points

ROOT = Path(__file__).resolve().parents[1]


def _proj(c):
    # minimal inline projector (viewer must not depend on python projection module being correct)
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
    cj = []
    for c in cams:
        Image.fromarray(render(c)).save(s / "frames" / f"{c.cam_id}.jpg")
        cj.append({**c.to_json(), "name": c.cam_id, "frame": f"frames/{c.cam_id}.jpg",
                   "live": {"type": "none", "url": None}, "projector": _proj(c)})
    (s / "scene.json").write_text(json.dumps({"name": "synthetic", "splat": "scene.ply", "cameras": cj}))
    H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(d))
    H.log_message = lambda *a: None
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_viewer_loads_and_toggles(site):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        exe = "/opt/pw-browsers/chromium" if Path("/opt/pw-browsers/chromium").exists() else None
        b = p.chromium.launch(executable_path=exe, args=["--no-sandbox", "--use-gl=swiftshader",
                                                          "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 800, "height": 600})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(site + "/viewer/index.html?scene=../scene/scene.json")
        pg.wait_for_function("window.__parallax && window.__parallax.ready === true", timeout=60000)
        info = pg.evaluate("({c: window.__parallax.cameras, s: window.__parallax.splats})")
        assert info["c"] == 3 and info["s"] == 20000
        pg.wait_for_timeout(1500)
        shot = np.array(Image.open(__import__("io").BytesIO(pg.locator("canvas").first.screenshot())))
        assert shot[..., :3].std() > 8, "canvas looks blank"
        toggles = pg.locator("[data-camera-toggle]")
        assert toggles.count() == 3
        t = toggles.nth(0); before = t.get_attribute("data-active")
        t.click(); pg.wait_for_timeout(300)
        assert t.get_attribute("data-active") != before
        box = pg.locator("canvas").first.bounding_box()
        pg.mouse.move(box["x"] + 400, box["y"] + 300); pg.mouse.down(); pg.mouse.move(box["x"] + 550, box["y"] + 320)
        pg.mouse.up(); pg.wait_for_timeout(500)
        shot2 = np.array(Image.open(__import__("io").BytesIO(pg.locator("canvas").first.screenshot())))
        assert np.abs(shot2.astype(int) - shot).mean() > 1, "orbit did not change the view"
        assert not errors, errors
        b.close()
