import http.server, io, shutil, socketserver, subprocess, threading, time
import numpy as np, pytest
from PIL import Image
from parallax.grabber import detect_kind, grab_frames, resolve
from parallax.types import CameraSource


def _jpg(i):
    a = np.zeros((120, 160, 3), np.uint8); a[:, :, 0] = (i * 37) % 255; a[10:50, 10 + i % 100:40 + i % 100] = 255
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG"); return b.getvalue()


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    d = tmp_path_factory.mktemp("hls")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10", "-t", "6",
                    "-c:v", "libx264", "-g", "10", "-f", "hls", "-hls_time", "1", "-hls_list_size", "0",
                    str(d / "live.m3u8")], check=True)
    counter = {"i": 0}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path.startswith("/snap.jpg"):
                counter["i"] += 1; b = _jpg(counter["i"])
                self.send_response(200); self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            elif self.path.startswith("/video.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame"); self.end_headers()
                try:
                    for i in range(200):
                        b = _jpg(i)
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(b) + b + b"\r\n")
                        time.sleep(0.05)
                except Exception:
                    pass
            elif self.path.startswith("/hls/"):
                p = d / self.path.split("/hls/")[1].split("?")[0]
                if not p.exists():
                    self.send_response(404); self.end_headers(); return
                b = p.read_bytes(); self.send_response(200)
                self.send_header("Content-Type", "application/vnd.apple.mpegurl" if p.suffix == ".m3u8" else "video/mp2t")
                self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            elif self.path.startswith("/page"):
                b = b'<html><body><h1>Town cam</h1><img src="/logo.png"><video src="/hls/live.m3u8"></video></body></html>'
                self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(b)
            else:
                self.send_response(404); self.end_headers()

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), H); srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_detect_kind():
    assert detect_kind("https://x.com/a/live.m3u8?token=1") == "hls"
    assert detect_kind("http://cam.example.org/axis-cgi/mjpg/video.cgi") == "mjpeg"
    assert detect_kind("https://www.youtube.com/watch?v=abcdefghijk") == "youtube"
    assert detect_kind("https://youtu.be/abcdefghijk") == "youtube"
    assert detect_kind("https://city.gov/cams/cam12.jpg") == "snapshot"
    assert detect_kind("https://www.earthcam.com/usa/newyork/timessquare/") == "page"


def _check(frames, n):
    assert len(frames) == n
    ts = [f.t for f in frames]
    assert all(b > a for a, b in zip(ts, ts[1:]))
    for f in frames:
        assert f.image.dtype == np.uint8 and f.image.ndim == 3 and f.image.shape[2] == 3 and f.image.shape[0] >= 100


def test_snapshot(server):
    fr = grab_frames(CameraSource("s", server + "/snap.jpg"), n=3, interval_s=0.2)
    _check(fr, 3)
    assert not np.array_equal(fr[0].image, fr[2].image)


def test_mjpeg(server):
    _check(grab_frames(CameraSource("m", server + "/video.mjpg", kind="mjpeg"), n=3, interval_s=0.2), 3)


def test_hls(server):
    fr = grab_frames(CameraSource("h", server + "/hls/live.m3u8"), n=2, interval_s=0.5)
    _check(fr, 2)
    assert fr[0].image.shape[:2] == (240, 320)


def test_page_resolves_embedded_stream(server):
    src = resolve(CameraSource("p", server + "/page"))
    assert src.kind == "hls" and src.url.endswith("live.m3u8")


def test_dead_url_raises(server):
    with pytest.raises(Exception):
        grab_frames(CameraSource("d", server + "/nope.jpg"), n=1, interval_s=0.1, timeout_s=5)


@pytest.mark.network
def test_youtube_resolves():
    src = resolve(CameraSource("y", "https://www.youtube.com/watch?v=jfKfPfyJRdk"))
    assert src.kind in ("hls", "youtube") and src.url.startswith("http")
