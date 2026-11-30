"""Harness (not an agent): check every discovered camera URL and grab one frame.
Frames are downscaled to <=960 px and faces/plates are blurred before saving."""
import concurrent.futures as cf, hashlib, json, re, subprocess, sys, tempfile
from pathlib import Path
import cv2, numpy as np, requests
sys.path.insert(0, str(Path(__file__).parent))
from common import RUN

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130 Safari/537.36"}
import threading
_tl = threading.local()


def _cascades():
    if not hasattr(_tl, "c"):
        _tl.c = [cv2.CascadeClassifier(cv2.data.haarcascades + n) for n in
                 ("haarcascade_frontalface_default.xml", "haarcascade_russian_plate_number.xml")]
    return _tl.c


def privacy_blur(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    for c in _cascades():
        for (x, y, w, h) in c.detectMultiScale(g, 1.1, 3, minSize=(8, 8)):
            roi = img[y:y + h, x:x + w]
            img[y:y + h, x:x + w] = cv2.GaussianBlur(roi, (0, 0), max(w, h) / 3 + 1)
    return img


def ffmpeg_frame(url, out, headers=None):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-rw_timeout", "15000000"]
    if headers:
        cmd += ["-user_agent", UA["User-Agent"]]
    cmd += ["-i", url, "-frames:v", "1", "-q:v", "3", str(out)]
    try:
        subprocess.run(cmd, timeout=40, capture_output=True)
    except subprocess.TimeoutExpired:
        return None
    return cv2.imread(str(out)) if Path(out).exists() else None


def youtube_url(url):
    try:
        r = subprocess.run(["yt-dlp", "-g", "-f", "best[height<=1080]/best", "--no-warnings", url],
                           capture_output=True, text=True, timeout=60)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    except Exception:
        return None


def try_url(url, tmp):
    u = url.lower()
    if "youtube.com" in u or "youtu.be" in u:
        s = youtube_url(url)
        return (ffmpeg_frame(s, tmp / "f.jpg"), "youtube") if s else (None, "youtube")
    if ".m3u8" in u or u.startswith("rtsp") or "mjpg" in u or "mjpeg" in u or "video.cgi" in u:
        return ffmpeg_frame(url, tmp / "f.jpg", True), "stream"
    r = requests.get(url, headers=UA, timeout=20, stream=True)
    ct = r.headers.get("content-type", "")
    if r.status_code >= 400:
        return None, f"http{r.status_code}"
    if ct.startswith("image/"):
        a = np.frombuffer(r.content, np.uint8)
        return cv2.imdecode(a, cv2.IMREAD_COLOR), "snapshot"
    if "multipart" in ct:
        r.close()
        return ffmpeg_frame(url, tmp / "f.jpg", True), "mjpeg"
    html = r.text[:2_000_000] if "html" in ct or "text" in ct else ""
    # page: look for an embedded stream / snapshot / YouTube id
    for pat in (r'https?://[^"\'\s<>]+\.m3u8[^"\'\s<>]*', r'(?:youtube\.com/embed/|youtube\.com/watch\?v=)([\w-]{11})',
                r'https?://[^"\'\s<>]+\.jpe?g(?:\?[^"\'\s<>]*)?'):
        for m in list(re.finditer(pat, html))[:4]:
            cand = m.group(0)
            if "youtube" in pat:
                cand = "https://www.youtube.com/watch?v=" + m.group(1)
            if cand.endswith((".jpg", ".jpeg")) and any(k in cand for k in ("logo", "thumb", "icon", "flag")):
                continue
            try:
                img, kind = try_url(cand, tmp)
            except Exception:
                continue
            if img is not None and img.shape[1] >= 320:
                return img, "page->" + kind
    return None, "page-nostream"


def probe(cam):
    cid = hashlib.sha1((cam.get("url") or "").encode()).hexdigest()[:12]
    out = RUN / "frames" / f"{cid}.jpg"
    res = dict(cam, id=cid, ok=False)
    if out.exists():
        im = cv2.imread(str(out))
        return dict(res, ok=True, frame=str(out), kind="cached", w=im.shape[1], h=im.shape[0])
    try:
        with tempfile.TemporaryDirectory() as t:
            img, kind = try_url(cam["url"], Path(t))
    except Exception as e:
        return dict(res, kind="error:" + type(e).__name__)
    if img is None or img.size == 0 or img.std() < 4:
        return dict(res, kind=kind)
    h, w = img.shape[:2]
    s = min(1.0, 960 / w)
    small = cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img
    cv2.imwrite(str(out), privacy_blur(small), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dict(res, ok=True, kind=kind, w=w, h=h, frame=str(out))


def main(workers=16):
    (RUN / "frames").mkdir(parents=True, exist_ok=True)
    cams, seen = [], set()
    for f in sorted((RUN / "discovery").glob("*.json")):
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        for c in data if isinstance(data, list) else data.get("cameras", []):
            u = (c.get("url") or c.get("stream_url") or c.get("snapshot_url") or "").strip()
            if not u.startswith("http") or u in seen:
                continue
            seen.add(u)
            c["url"] = u
            c["job"] = f.stem
            cams.append(c)
    with cf.ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(probe, cams))
    (RUN / "cameras.json").write_text(json.dumps(results, indent=1))
    print(f"probed {len(results)} cameras, {sum(r['ok'] for r in results)} working")


if __name__ == "__main__":
    main()
