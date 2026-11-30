"""End-to-end on synthetic webcams served locally (CPU backends). Implemented in the integration phase."""
import http.server, io, json, socketserver, threading, time
from pathlib import Path
import numpy as np, pytest
from PIL import Image
from synth import cameras, render, with_movers


@pytest.fixture(scope="module")
def cams_server():
    cams = cameras(4, 320, 240); bgs = {c.cam_id: render(c) for c in cams}
    rng = np.random.default_rng(0)

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            cid = self.path.strip("/").split(".")[0]
            if cid not in bgs:
                self.send_response(404); self.end_headers(); return
            b = io.BytesIO(); Image.fromarray(with_movers(bgs[cid], rng, 2, 0.1)).save(b, "JPEG", quality=95)
            self.send_response(200); self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(b.getvalue()))); self.end_headers(); self.wfile.write(b.getvalue())

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", cams
    srv.shutdown()


def test_pipeline_synthetic(tmp_path, cams_server):
    from parallax.pipeline import run
    url, cams = cams_server
    place = {"name": "synthetic corner", "cams": [{"id": c.cam_id, "url": f"{url}/{c.cam_id}.jpg"} for c in cams]}
    sj = run(place, str(tmp_path / "out"), minutes=0.2, pose_backend="cpu", splat_backend="cpu",
             blur_backend="cpu", frames_per_cam=12)
    scene = json.loads(Path(sj).read_text())
    base = Path(sj).parent
    assert (base / scene["splat"]).exists()
    assert len(scene["cameras"]) >= 3
    for c in scene["cameras"]:
        assert (base / c["frame"]).exists() and len(c["projector"]["viewMatrix"]) == 16
        assert c["live"]["url"].startswith("http")
