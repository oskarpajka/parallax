"""Debug harness mirroring tests/test_viewer.py with extra diagnostics.
Run: python debug_viewer.py [backend]   (backend: auto|webgl2|webgpu)
Not committed (git-excluded): local development aid.
"""
import functools, http.server, io, json, shutil, socketserver, sys, threading
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tests"))
from synth import cameras, render, scene_points
from parallax.splat_io import write_splat_ply
from test_viewer import _proj

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "auto"
OUT = Path("/tmp/viewer-debug"); OUT.mkdir(exist_ok=True)


def build_site(tmp):
    d = tmp / "site"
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
    return d


def serve(d):
    H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(d))
    H.log_message = lambda *a: None
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}", srv


def main():
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    d = build_site(tmp)
    url, srv = serve(d)
    with sync_playwright() as p:
        exe = "/opt/pw-browsers/chromium" if Path("/opt/pw-browsers/chromium").exists() else None
        b = p.chromium.launch(executable_path=exe, args=["--no-sandbox", "--use-gl=swiftshader",
                                                          "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 800, "height": 600})
        logs, errors = [], []
        pg.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(f"{url}/viewer/index.html?scene=../scene/scene.json&backend={BACKEND}")
        try:
            pg.wait_for_function("window.__parallax && window.__parallax.ready === true", timeout=60000)
        except Exception:
            pass
        info = pg.evaluate("({...window.__parallax, backend: window.__parallaxApp && window.__parallaxApp.backend && window.__parallaxApp.backend.name, quality: window.__parallaxApp && window.__parallaxApp.quality, active: window.__parallaxApp && [...window.__parallaxApp.active]})")
        print("state:", json.dumps(info, default=str))
        pg.wait_for_timeout(1500)
        shot = np.array(Image.open(io.BytesIO(pg.locator("canvas").first.screenshot())))
        Image.fromarray(shot).save(OUT / "shot0.png")
        print(f"shot0 std={shot[..., :3].std():.1f} mean={shot[..., :3].mean():.1f}")
        # toggle all cameras on
        for i in range(3):
            pg.locator(f"[data-camera-toggle]").nth(i).click()
            pg.wait_for_timeout(120)
        states = [pg.locator("[data-camera-toggle]").nth(i).get_attribute("data-active") for i in range(3)]
        print("after click, data-active:", states)
        pg.wait_for_timeout(1200)
        shot1 = np.array(Image.open(io.BytesIO(pg.locator("canvas").first.screenshot())))
        Image.fromarray(shot1).save(OUT / "shot1_allcams.png")
        print(f"shot1 std={shot1[..., :3].std():.1f} mean={shot1[..., :3].mean():.1f} "
              f"meandiff={np.abs(shot1.astype(int)-shot).mean():.2f}")
        # orbit
        box = pg.locator("canvas").first.bounding_box()
        pg.mouse.move(box["x"] + 400, box["y"] + 300); pg.mouse.down()
        pg.mouse.move(box["x"] + 550, box["y"] + 320)
        pg.mouse.up(); pg.wait_for_timeout(500)
        shot2 = np.array(Image.open(io.BytesIO(pg.locator("canvas").first.screenshot())))
        Image.fromarray(shot2).save(OUT / "shot2_orbit.png")
        print(f"orbit meandiff={np.abs(shot2.astype(int)-shot1).mean():.2f}")
        # fps-ish
        f = pg.evaluate("window.__parallaxApp.fps")
        print("fps estimate:", round(f or 0, 1))
        print("console:", *logs[:40], sep="\n  ")
        print("pageerrors:", errors or "none")
        b.close()
    srv.shutdown()


if __name__ == "__main__":
    main()
