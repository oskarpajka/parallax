"""Measure initial-viewpoint fidelity + fps of the viewer (dev aid, not committed tests).
Usage: python measure_viewpoint.py <scene_url_path> <out_prefix>
Serves repo root, loads viewer, waits ready, dumps camera state + screenshot + metrics JSON.
"""
import json, sys, threading, socketserver, http.server, functools
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
SCENE = sys.argv[1] if len(sys.argv) > 1 else "results/times-square/scene.json"
OUT = sys.argv[2] if len(sys.argv) > 2 else "before"

H = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
H.log_message = lambda *a: None
srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H); srv.daemon_threads = True
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}"

scene = json.loads((ROOT / SCENE).read_text())
c0 = next((c for c in scene["cameras"] if c.get("R") and c.get("t") and c.get("K")), None)
assert c0, "no posed camera"
R0 = np.array(c0["R"]); t0 = np.array(c0["t"]); K0 = np.array(c0["K"])
C0 = -(R0.T @ t0)                      # camera center
fwd0 = R0[2]                            # viewing direction (cam z axis in world)
fx, fy = K0[0, 0], K0[1, 1]
W, H0 = c0["width"], c0["height"]
vfov_exp = 2 * np.degrees(np.arctan(H0 / (2 * fy)))

with sync_playwright() as p:
    exe = "/opt/pw-browsers/chromium" if Path("/opt/pw-browsers/chromium").exists() else None
    b = p.chromium.launch(executable_path=exe, args=["--no-sandbox", "--use-gl=swiftshader",
                                                      "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": 960, "height": 540})
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(f"{base}/viewer/index.html?scene=../../{SCENE}" if not SCENE.startswith("http") else SCENE)
    pg.wait_for_function("window.__parallax && window.__parallax.ready === true", timeout=60000)
    pg.wait_for_timeout(2500)
    st = pg.evaluate("""() => {
      const a = window.__parallaxApp;
      return { pos: a.camera.position.toArray(), quat: a.camera.quaternion.toArray(),
               fov: a.camera.fov, target: a.controls.target.toArray(),
               backend: a.backend.name, fps: a.fps, splats: a.splatCount };
    }""")
    shot = np.array(Image.open(__import__("io").BytesIO(pg.screenshot(clip={"x": 0, "y": 0, "width": 960, "height": 540}))))
    b.close()
srv.shutdown()

# viewer forward from quaternion (three: column-major xyzw)
x, y, z, w = st["quat"]
Rq = np.array([
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
fwd_v = Rq @ np.array([0, 0, -1.0])

scene_r = float(np.linalg.norm(np.array(st["target"]) - np.array(st["pos"])))
metrics = {
    "backend": st["backend"], "fps_ema": st["fps"], "splats": st["splats"],
    "pos_err": float(np.linalg.norm(np.array(st["pos"]) - C0)),
    "orient_err_deg": float(np.degrees(np.arccos(np.clip(fwd_v @ fwd0 / (np.linalg.norm(fwd_v) * np.linalg.norm(fwd0)), -1, 1)))),
    "fov": st["fov"], "fov_expected": vfov_exp, "fov_err": abs(st["fov"] - vfov_exp),
    "target_dist": scene_r, "page_errors": errs,
}
Image.fromarray(shot).save(f"/tmp/{OUT}_initial.png")

# correlation of the initial view with the webcam's own (blurred) cached frame
frame_rel = next((c.get("frame") for c in scene["cameras"] if c is c0), None)
if frame_rel:
    fr = np.array(Image.open(ROOT / Path(SCENE).parent / frame_rel).convert("L").resize((96, 54)))
    v = np.array(Image.fromarray(shot).convert("L").resize((96, 54)))
    a = fr - fr.mean(); bb = v - v.mean()
    metrics["frame_corr"] = float((a * bb).sum() / (np.linalg.norm(a) * np.linalg.norm(bb) + 1e-9))

print(json.dumps(metrics, indent=1))
