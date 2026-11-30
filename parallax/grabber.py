"""Stream grabber (CPU). Pulls frames from public webcams: HLS (.m3u8), MJPEG (multipart), snapshot
images (refreshing .jpg/.png), YouTube live (via yt-dlp), and camera pages (find the embedded feed).

Design notes:
- HTTP goes through `requests`; image decode through OpenCV (bundles FFmpeg on Windows/macOS/Linux),
  with a PIL fallback, and a fallback to an external ffmpeg binary (PATH, then imageio-ffmpeg) for
  streams OpenCV cannot open. No shell-isms, no platform-specific paths.
- Every capture is bounded by a single monotonic deadline (`timeout_s`); transient network errors are
  retried until the deadline, client errors (HTTP 4xx) fail fast.
- Frame timestamps are wall-clock capture times on our side, forced strictly increasing.
- Privacy: only public sources the caller configures; nothing is written to disk and no
  identification/tracking of people happens here.
"""
from __future__ import annotations

import io
import re
import shutil
import subprocess
import threading
import time
from dataclasses import replace
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlsplit, urlunsplit

import cv2
import numpy as np
import requests
from PIL import Image

from parallax.types import CameraSource, Frame

__all__ = ["GrabError", "detect_kind", "resolve", "grab_frames"]


class GrabError(RuntimeError):
    """A source could not be resolved or enough frames could not be captured."""

    def __init__(self, msg: str, got_frames: int = 0):
        super().__init__(msg)
        self.got_frames = got_frames


_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; parallax-grabber/0.1; public webcam frames)",
    "Accept": "image/jpeg, image/png, multipart/x-mixed-replace, text/html, application/vnd.apple.mpegurl, */*;q=0.8",
}
_HTTP_TIMEOUT = (5.0, 15.0)   # (connect, read) seconds for plain requests
_STREAM_TIMEOUT = (5.0, 15.0)  # read timeout applies between chunks of a stream
_RETRY_DELAY_S = 0.3
_CV_OPEN_TIMEOUT_MS = 20000.0
_CV_READ_TIMEOUT_MS = 15000.0
_JPEG_SOI, _JPEG_EOI = b"\xff\xd8", b"\xff\xd9"


# --------------------------------------------------------------------------- helpers

class _Clock:
    """Wall-clock timestamps, forced strictly increasing."""

    def __init__(self) -> None:
        self._last = float("-inf")

    def stamp(self) -> float:
        t = time.time()
        if t <= self._last:
            t = self._last + 1e-6
        self._last = t
        return t


def _clone(src: CameraSource, **kw) -> CameraSource:
    kw.setdefault("meta", dict(src.meta))
    return replace(src, **kw)


def _check_deadline(deadline: float, what: str) -> None:
    if time.monotonic() >= deadline:
        raise GrabError(f"timed out: {what}")


def _sleep_until(when: float, deadline: float) -> None:
    """Sleep until monotonic time `when`, never past `deadline`."""
    now = time.monotonic()
    if now >= when or now >= deadline:
        return
    time.sleep(min(when - now, deadline - now))


def _decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG/PNG bytes to an HxWx3 uint8 RGB array."""
    if not data:
        raise ValueError("empty image data")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is not None and img.size:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    with Image.open(io.BytesIO(data)) as im:  # PIL fallback for exotic formats
        return np.array(im.convert("RGB"), dtype=np.uint8)


def _iter_jpegs(chunks):
    """Yield JPEG blobs (SOI..EOI) from a byte-chunk iterator; handles markers split across chunks."""
    buf = bytearray()
    for chunk in chunks:
        buf.extend(chunk)
        while True:
            s = buf.find(_JPEG_SOI)
            if s < 0:
                del buf[:max(0, len(buf) - 1)]  # last byte may complete a split marker
                break
            e = buf.find(_JPEG_EOI, s + 2)
            if e < 0:
                del buf[:s]
                break
            yield bytes(buf[s:e + 2])
            del buf[:e + 2]


def _multipart_boundary(content_type: str) -> bytes | None:
    m = re.search(r'boundary\s*=\s*"?([^";]+)"?', content_type or "", re.I)
    if not m:
        return None
    return m.group(1).strip().encode("latin-1", "replace") or None


def _iter_multipart_parts(chunks, boundary: bytes):
    """Yield raw parts (headers + body) of a multipart/x-mixed-replace stream."""
    open_mark = b"--" + boundary
    close_mark = b"\r\n--" + boundary
    buf = bytearray()
    scan = 0
    part_at = None  # start of the current part's payload, None while looking for a boundary
    for chunk in chunks:
        buf.extend(chunk)
        while True:
            if part_at is None:
                i = buf.find(open_mark, scan)
                if i < 0:
                    scan = max(0, len(buf) - len(open_mark) + 1)
                    if scan > 262144:  # drop preamble garbage, keep a marker-width tail
                        del buf[:scan]
                        scan = 0
                    break
                eol = buf.find(b"\r\n", i + len(open_mark))
                if eol < 0:  # boundary line not fully received yet
                    if i > 262144:
                        del buf[:i]
                        scan = 0
                    else:
                        scan = i
                    break
                part_at = eol + 2
                if part_at > 262144:
                    del buf[:part_at]
                    part_at = 0
                scan = part_at
            j = buf.find(close_mark, scan)
            if j < 0:
                scan = max(part_at, len(buf) - len(close_mark) + 1)
                break
            yield bytes(buf[part_at:j])
            del buf[:j + 2]  # next part's "--boundary" starts right after the CRLF
            scan = 0
            part_at = None


def _part_image(payload: bytes) -> bytes | None:
    """Extract the image bytes from one multipart part; None if the part carries no image."""
    i = payload.find(b"\r\n\r\n")
    if i >= 0:
        headers = payload[:i].decode("latin-1", "replace")
        body = payload[i + 4:]
        m = re.search(r"content-length\s*:\s*(\d+)", headers, re.I)
        if m:
            body = body[:int(m.group(1))]
        elif body[-2:] == b"\r\n":  # multipart framing, not image data
            body = body[:-2]
        return body or None
    if payload[:2] == _JPEG_SOI:  # server sent a bare JPEG part, no headers
        return payload
    return None


# --------------------------------------------------------------------------- detect_kind

def detect_kind(url: str) -> str:
    """Return 'hls' | 'mjpeg' | 'snapshot' | 'youtube' | 'page' from the URL alone (no network)."""
    p = urlparse(url)
    host = (p.hostname or "").lower()
    path = p.path.lower()
    if host == "youtu.be" or host == "youtube.com" or host.endswith(".youtube.com"):
        return "youtube"
    if re.search(r"\.(m3u8|mpd)$", path):
        return "hls"
    if "mjpg" in path or "mjpeg" in path:
        return "mjpeg"
    if re.search(r"\.(jpe?g|png)$", path):
        return "snapshot"
    return "page"


# --------------------------------------------------------------------------- resolve

_PAGE_CANDIDATES = [  # (kind, regex over raw HTML), in priority order
    ("hls", re.compile(r"""[^"'<>\s]+?\.m3u8(?:\?[^"'<>\s]*)?""", re.I)),
    ("mjpeg", re.compile(r"""[^"'<>\s]+?(?:\.mjpe?g(?:\?[^"'<>\s]*)?|video\.cgi[^"'<>\s]*)""", re.I)),
    ("youtube", re.compile(r"""(?:https?://)?(?:[\w-]+\.)*(?:youtube\.com|youtu\.be)/[^"'<>\s]+""", re.I)),
    ("snapshot", re.compile(r"""[^"'<>\s]+?\.(?:jpe?g|png)(?:\?[^"'<>\s]*)?""", re.I)),
]
_PAGE_JUNK = re.compile(r"(logo|icon|favicon|banner|sprite|analytics|pixel|/ads?[/._-])", re.I)


def resolve(source: CameraSource) -> CameraSource:
    """Network-resolve a source to a directly grabbable one (kind set; page/youtube -> stream URL).

    snapshot/mjpeg/hls sources are returned unchanged (with kind filled in). Pages are searched for an
    embedded stream (hls > mjpeg > youtube > snapshot); YouTube watch/embed URLs are resolved by
    yt-dlp to a direct media URL (kind 'hls' when an HLS variant is available, else 'youtube').
    """
    src = _clone(source)
    if src.kind is None:
        src.kind = detect_kind(src.url)
    if src.kind == "page":
        src = _resolve_page(src)
    elif src.kind == "youtube":
        src = _resolve_youtube(src)
    return src


_IMAGE_MAGIC = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"BM")


def _looks_like_image(data: bytes) -> bool:
    if any(data.startswith(m) for m in _IMAGE_MAGIC):
        return True
    return data[:4] == b"RIFF" and data[8:12] == b"WEBP"


def _resolve_page(src: CameraSource) -> CameraSource:
    r = requests.get(src.url, headers=_HEADERS, timeout=_HTTP_TIMEOUT)
    r.raise_for_status()
    ctype = (r.headers.get("Content-Type") or "").split(";")[0].strip().lower()
    if ctype.startswith("image/") or (not ctype and _looks_like_image(r.content[:16])):
        # snapshot endpoints without an image extension (e.g. .../image)
        return _clone(src, kind="snapshot", url=r.url, meta={**src.meta, "page": src.url})
    html = r.text
    for kind, rx in _PAGE_CANDIDATES:
        for cand in rx.findall(html):
            url = urljoin(r.url, cand.strip())
            if not url.startswith(("http://", "https://")):
                continue
            if kind == "snapshot" and _PAGE_JUNK.search(url):
                continue
            if url.rstrip("/") == src.url.rstrip("/"):
                continue
            return _clone(src, kind=kind, url=url, meta={**src.meta, "page": src.url})
    raise GrabError(f"no embedded stream found in page {src.url}")


def _pick_format(fmts: list[dict]) -> dict:
    """Best video format for frame grabbing: audio-only formats excluded, capped at 1080p."""
    video = [f for f in fmts if (f.get("vcodec") or "none") not in ("", "none") and f.get("height")]
    if not video:
        raise GrabError("youtube: no video formats available")
    capped = [f for f in video if f["height"] <= 1080] or video
    return max(capped, key=lambda f: (f["height"], f.get("tbr") or 0))


def _resolve_youtube(src: CameraSource) -> CameraSource:
    try:
        import yt_dlp
    except ImportError as e:  # pragma: no cover - yt-dlp is in requirements.txt
        raise GrabError(f"yt-dlp is required for YouTube sources: {e}") from e
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True,
            "socket_timeout": 15, "retries": 2}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(src.url, download=False)
    except Exception as e:
        raise GrabError(f"youtube: could not resolve {src.url}: {e}") from e
    if not info:
        raise GrabError(f"youtube: no metadata for {src.url}")
    fmts = [f for f in (info.get("formats") or []) if f.get("url")]
    if not fmts and info.get("url"):
        fmts = [info]
    if not fmts:
        raise GrabError(f"youtube: no playable formats for {src.url}")
    hls = [f for f in fmts if str(f.get("protocol") or "").startswith("m3u8")]
    best = _pick_format(hls or fmts)
    meta = {k: v for k, v in (("title", info.get("title")), ("duration", info.get("duration"))) if v}
    meta.update(src.meta)
    return _clone(src, kind="hls" if hls else "youtube", url=best["url"], meta=meta)


# --------------------------------------------------------------------------- grabbers

def _bust_cache(url: str) -> str:
    """Add a per-request cache-bust param so CDNs/proxies cannot keep serving a stale snapshot."""
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query) if k not in ("t", "_")]
    query.append(("_", str(int(time.time() * 1000))))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def _grab_snapshot(src: CameraSource, n: int, interval_s: float, deadline: float) -> list[Frame]:
    """Poll a refreshing snapshot URL; 4xx fail fast, anything else retries until the deadline.
    Identical responses twice in a row switch to cache-busted requests: a stale proxy entry
    must not masquerade as a frozen camera or poison staleness checks."""
    out: list[Frame] = []
    clock = _Clock()
    next_at = time.monotonic()
    last_err: Exception | None = None
    url, stale, last_content = src.url, 0, b""
    while len(out) < n:
        _sleep_until(next_at, deadline)
        _check_deadline(deadline, f"snapshot {src.cam_id}: got {len(out)}/{n} frames; last error: {last_err!r}")
        try:
            r = requests.get(url, headers=_HEADERS, timeout=_HTTP_TIMEOUT)
            r.raise_for_status()
            if out and r.content == last_content:
                stale += 1
                if stale >= 2:
                    url = _bust_cache(src.url)
            else:
                stale = 0
            last_content = r.content
            out.append(Frame(src.cam_id, clock.stamp(), _decode_image(r.content)))
            next_at = max(next_at, time.monotonic()) + interval_s
            last_err = None
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else 0
            if 400 <= status < 500:
                raise GrabError(f"snapshot {src.url}: HTTP {status}") from e
            last_err = e
            next_at = time.monotonic() + _RETRY_DELAY_S
        except (requests.RequestException, ValueError, OSError) as e:
            last_err = e
            next_at = time.monotonic() + _RETRY_DELAY_S
    return out


def _grab_mjpeg(src: CameraSource, n: int, interval_s: float, deadline: float) -> list[Frame]:
    """Sample frames from a multipart MJPEG stream about interval_s apart."""
    out: list[Frame] = []
    clock = _Clock()
    next_at = time.monotonic()
    with requests.get(src.url, headers=_HEADERS, stream=True, timeout=_STREAM_TIMEOUT) as r:
        r.raise_for_status()
        boundary = _multipart_boundary(r.headers.get("Content-Type", ""))
        chunks = r.iter_content(65536)
        parts = _iter_multipart_parts(chunks, boundary) if boundary else _iter_jpegs(chunks)
        for payload in parts:
            _check_deadline(deadline, f"mjpeg {src.cam_id}: got {len(out)}/{n} frames")
            if out and time.monotonic() < next_at:
                continue  # frames arrive faster than the sampling interval: skip ahead
            body = _part_image(payload)
            if not body:
                continue
            try:
                img = _decode_image(body)
            except (ValueError, OSError):
                continue  # corrupt part: skip it
            out.append(Frame(src.cam_id, clock.stamp(), img))
            if len(out) == n:
                return out
            next_at = max(next_at, time.monotonic()) + interval_s
    raise GrabError(f"mjpeg {src.url}: stream ended with {len(out)}/{n} frames", got_frames=len(out))


def _grab_hls(src: CameraSource, n: int, interval_s: float, deadline: float) -> list[Frame]:
    """Grab frames from an HLS (or direct media) URL: OpenCV first, external ffmpeg as fallback."""
    try:
        return _grab_hls_cv2(src, n, interval_s, deadline)
    except GrabError as e:
        if e.got_frames:
            raise
        return _grab_hls_ffmpeg(src, n, interval_s, deadline)


def _grab_hls_cv2(src: CameraSource, n: int, interval_s: float, deadline: float) -> list[Frame]:
    cap = cv2.VideoCapture()
    for prop, ms in ((getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None), _CV_OPEN_TIMEOUT_MS),
                     (getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None), _CV_READ_TIMEOUT_MS)):
        if prop is not None:
            try:
                cap.set(prop, ms)
            except cv2.error:
                pass
    if not cap.open(src.url, cv2.CAP_FFMPEG):
        raise GrabError(f"hls: OpenCV cannot open {src.url}")
    out: list[Frame] = []
    clock = _Clock()
    next_at = time.monotonic()
    fails = 0
    try:
        while len(out) < n:
            _check_deadline(deadline, f"hls {src.cam_id}: got {len(out)}/{n} frames")
            if out:
                _sleep_until(next_at, deadline)
            ok, img = cap.read()
            if not ok or img is None or not img.size:
                fails += 1
                if fails > 8:
                    raise GrabError(f"hls {src.url}: stream ended with {len(out)}/{n} frames",
                                    got_frames=len(out))
                time.sleep(0.05)
                continue
            out.append(Frame(src.cam_id, clock.stamp(),
                             cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2RGB)))
            next_at = max(next_at, time.monotonic()) + interval_s
            fails = 0
        return out
    finally:
        cap.release()


def _ffmpeg_exe() -> str | None:
    """Locate an ffmpeg binary: PATH first, then the imageio-ffmpeg wheel."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _grab_hls_ffmpeg(src: CameraSource, n: int, interval_s: float, deadline: float) -> list[Frame]:
    exe = _ffmpeg_exe()
    if exe is None:
        raise GrabError(f"hls: cannot open {src.url} with OpenCV and no ffmpeg binary is available")
    rate = 1.0 / interval_s if interval_s > 0 else None
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-rw_timeout", "15000000",
           "-i", src.url, "-an", "-sn", "-dn"]
    if rate:
        cmd += ["-vf", f"fps={rate:.4f}"]
    cmd += ["-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "3", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err_tail: list[bytes] = []
    threading.Thread(target=lambda: err_tail.append(proc.stderr.read()[-2000:]), daemon=True).start()
    out: list[Frame] = []
    clock = _Clock()
    next_at = time.monotonic()
    try:
        for jpg in _iter_jpegs(iter(lambda: proc.stdout.read(65536), b"")):
            _check_deadline(deadline, f"hls {src.cam_id}: got {len(out)}/{n} frames")
            try:
                img = _decode_image(jpg)
            except (ValueError, OSError):
                continue
            out.append(Frame(src.cam_id, clock.stamp(), img))
            if len(out) == n:
                return out
            next_at = max(next_at, time.monotonic()) + interval_s
            _sleep_until(next_at, deadline)  # pace wall-clock sampling; live frames wait in the pipe
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if len(out) < n:
        detail = err_tail[0].decode("utf-8", "replace").strip() if err_tail else ""
        raise GrabError(f"hls: ffmpeg got {len(out)}/{n} frames from {src.url}"
                        + (f": {detail}" if detail else ""), got_frames=len(out))
    return out


_GRABBERS = {
    "snapshot": _grab_snapshot,
    "mjpeg": _grab_mjpeg,
    "hls": _grab_hls,
    "youtube": _grab_hls,  # post-resolve youtube = a direct (non-HLS) media URL
}


# --------------------------------------------------------------------------- grab_frames

def grab_frames(source: CameraSource, n: int, interval_s: float = 1.0, timeout_s: float = 60) -> list[Frame]:
    """Grab n RGB frames about interval_s apart. Timestamps strictly increasing. Raise on total failure."""
    n = int(n)
    if n <= 0:
        return []
    interval_s = max(0.0, float(interval_s))
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    src = _clone(source)
    if src.kind is None:
        src.kind = detect_kind(src.url)
    if src.kind in ("page", "youtube"):
        src = resolve(src)
    handler = _GRABBERS.get(src.kind)
    if handler is None:
        raise GrabError(f"unsupported source kind: {src.kind!r} for {src.url}")
    return handler(src, n, interval_s, deadline)
