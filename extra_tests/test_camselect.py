"""Offline tests for parallax.camselect and the pipeline's camera-selection path.
Serves synthetic webcams from localhost: two overlapping live cams, a frozen feed,
a recorded loop, a dead URL and a duplicate listing."""
import http.server
import io
import socketserver
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from synth import cameras, render, with_movers


def _jpeg(img: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(img).save(b, "JPEG", quality=95)
    return b.getvalue()


@pytest.fixture(scope="module")
def server():
    cams = cameras(3, 320, 240)
    bgs = [render(c) for c in cams]
    rng = np.random.default_rng(0)
    loop_imgs = [with_movers(bgs[0], np.random.default_rng(i), 3, 0.2) for i in range(3)]
    loop_at = {"i": 0}
    frozen = with_movers(bgs[2], np.random.default_rng(99), 3, 0.2)

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            path = self.path.strip("/").split("?")[0]
            if path == "dead.jpg":
                self.send_response(404)
                self.end_headers()
                return
            if path == "frozen.jpg":
                data = _jpeg(frozen)
            elif path == "loop.jpg":
                data = _jpeg(loop_imgs[loop_at["i"] % len(loop_imgs)])
                loop_at["i"] += 1
            elif path in ("a.jpg", "dup.jpg"):
                data = _jpeg(with_movers(bgs[0], rng, 3, 0.2))
            elif path == "b.jpg":
                data = _jpeg(with_movers(bgs[1], rng, 3, 0.2))
            else:
                self.send_response(404)
                self.end_headers()
                return
            payload = data
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _place(url, **over):
    cams = [
        {"id": "a", "name": "live a", "url": f"{url}/a.jpg"},
        {"id": "b", "name": "live b", "url": f"{url}/b.jpg"},
        {"id": "frozen", "name": "frozen", "url": f"{url}/frozen.jpg"},
        {"id": "loop", "name": "loop", "url": f"{url}/loop.jpg"},
        {"id": "dead", "name": "dead", "url": f"{url}/dead.jpg"},
        {"id": "dup", "name": "duplicate of a (cache-bust param)", "url": f"{url}/a.jpg?t=123"},
    ]
    return {"name": "synthetic", "cams": cams, **over}


KW = dict(max_cams=3, probe_frames=4, probe_interval_s=0.3, probe_timeout_s=25,
          blur_backend="cpu")


def test_selection_drops_stale_looping_dead_and_duplicates(server):
    from parallax.camselect import select_cameras
    sel = select_cameras(_place(server), **KW)
    assert sel.cams[0]["id"] in ("a", "b") and sel.cams[1]["id"] in ("a", "b")
    ids = [c["id"] for c in sel.cams]
    assert ids == ["a", "b"]  # 2 live overlapping cams, capped at 3
    reasons = " ".join(sel.report["dropped"])
    assert "frozen" in reasons and "loop" in reasons and "dead" in reasons
    assert any("duplicate" in d for d in sel.report["dropped"])
    v = sel.report["liveness"]
    assert v["frozen"]["verdict"] == "frozen"
    assert v["loop"]["verdict"] == "loop"
    assert v["dead"]["verdict"] == "dead"
    assert v["a"]["verdict"] == "live" and v["b"]["verdict"] == "live"
    (a, b) = sorted(["a", "b"])
    assert sel.report["overlap_inliers"][f"{a}|{b}"] >= 15


def test_liveness_verdicts_direct():
    from parallax.camselect import liveness
    from parallax.types import Frame
    img = np.zeros((8, 8, 3), np.uint8)
    img[0, 0, 0] = 1  # byte-level distinct but below the motion threshold
    assert liveness([Frame("x", 0.0, img), Frame("x", 1.0, img.copy())]).verdict == "frozen"
    a = np.zeros((8, 8, 3), np.uint8)
    b = np.full((8, 8, 3), 200, np.uint8)
    c = np.full((8, 8, 3), 90, np.uint8)
    assert liveness([Frame("x", 0.0, a), Frame("x", 1.0, b)]).verdict == "live"
    loop = [Frame("x", float(i), m) for i, m in enumerate([a, b, c, a, b, c])]
    assert liveness(loop).verdict == "loop"
    flap = [Frame("x", float(i), m) for i, m in enumerate([a, b, a, b, a, b])]
    assert flap and liveness(flap).verdict == "live"  # CDN cache flap, not a loop
    assert liveness([Frame("x", 0.0, a)]).verdict == "partial"
    assert liveness([]).verdict == "dead"


def test_liveness_flags_moving_mount():
    from parallax.camselect import liveness
    from parallax.types import Frame
    rng = np.random.default_rng(3)
    base = (rng.random((96, 96, 3)) * 255).astype(np.uint8)
    frames = [Frame("ptz", float(i), np.roll(np.roll(base, 14 * i, axis=0), 9 * i, axis=1))
              for i in range(5)]
    assert liveness(frames).verdict == "moving"


def test_pipeline_selection_end_to_end(server, tmp_path):
    """run() with max_cams probes, drops the bad feeds and still produces a scene."""
    from parallax.pipeline import run
    sj = run(_place(server), str(tmp_path / "out"), minutes=0.3, pose_backend="cpu",
             splat_backend="cpu", blur_backend="cpu", frames_per_cam=10, max_cams=3,
             probe_frames=4, probe_interval_s=0.3)
    base = Path(sj).parent
    scene_ids = {c["id"] for c in __import__("json").loads(Path(sj).read_text())["cameras"]}
    assert scene_ids <= {"a", "b"}
    report = __import__("json").loads((base / "selection.json").read_text())
    assert report["selected"] == ["a", "b"]
