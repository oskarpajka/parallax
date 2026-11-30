"""Face and licence-plate blurring (anonymisation only).

Backends
- ``cpu``/``local``: pure OpenCV — Haar cascade faces (alt2 primary, default-cascade recall
  fallback, cheap crop re-detection for confidence) plus a gradient-based plate heuristic.
  No NN weights ship with the repo and pip OpenCV has no CUDA DNN build, so the local detector
  deliberately stays CPU/portable (OpenCV internal threading); cross-platform by construction.
  If a YuNet ONNX is already cached locally (see ``local_model_path``) ``local`` upgrades to it.
- ``modal``: strong NN detector (OpenCV Zoo YuNet) run on a Modal GPU (GPU type from env
  ``PARALLAX_GPU``, default T4); model weights cached in the ``parallax-weights`` Modal volume.
  Plates use the same local heuristic (they do not need a GPU). If Modal is unreachable the
  detector falls back to the CPU one with a warning — anonymisation must never be skipped.
- ``auto``: local CUDA (torch) if present, else Modal if configured, else CPU.

Privacy: detection is used only for anonymisation — no identification, recognition or tracking.
Detections are blurred irreversibly (block-average mosaic, then softened, so no high-frequency
information survives; regions outside padded boxes are untouched).
"""
from __future__ import annotations

import os
import warnings

import cv2
import numpy as np

SUPPORTED_LABELS = ("face", "plate")

# --- tunables -----------------------------------------------------------------
_BOX_PAD = 0.15            # relative padding added around each detection box
_PIXEL_FRACTION = 0.10    # mosaic block size as a fraction of the region's short side
_MAX_DETECT_SIDE = 1600   # detector runs on at most this long side (boxes are mapped back)
_HAAR_SCALE = 1.08
_HAAR_NEIGHBORS = 6
_HAAR_MIN_SIZE = (20, 20)  # in the (possibly down-scaled) detection image
_YUNET_SCORE = 0.6
_NMS_IOU = 0.4

_YUNET_NAME = "face_detection_yunet_2023mar.onnx"
_YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
              + _YUNET_NAME)
_MODAL_GPU = {"T4": "T4", "L4": "L4", "A10G": "A10G", "A100": "A100-40GB", "A100-40GB": "A100-40GB",
              "A100-80GB": "A100-80GB", "L40S": "L40S", "H100": "H100"}


# --- image / box helpers -------------------------------------------------------
def _as_rgb_u8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"expected an HxWx3 RGB image, got shape {arr.shape}")
    if arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _box_xyxy(item) -> tuple[float, float, float, float]:
    seq = item["box"] if isinstance(item, dict) else item
    x0, y0, x1, y1 = (float(v) for v in list(seq)[:4])
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return x0, y0, x1, y1


def _pad_clip(box, w: int, h: int, pad: float = _BOX_PAD) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    return (int(np.clip(round(x0 - px), 0, w - 1)), int(np.clip(round(y0 - py), 0, h - 1)),
            int(np.clip(round(x1 + px), 1, w)), int(np.clip(round(y1 + py), 1, h)))


def _iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _nms(dets: list[dict], iou_thr: float = _NMS_IOU) -> list[dict]:
    keep: list[dict] = []
    for d in sorted(dets, key=lambda d: d["score"], reverse=True):
        if all(_iou(d["box"], k["box"]) < iou_thr for k in keep):
            keep.append(d)
    return keep


def _nms_by_label(dets: list[dict], iou_thr: float = _NMS_IOU) -> list[dict]:
    """Per-label non-max suppression (a plate overlapping a face must not suppress it)."""
    out: list[dict] = []
    for label in SUPPORTED_LABELS:
        out.extend(_nms([d for d in dets if d["label"] == label], iou_thr))
    return out


def local_model_path() -> str | None:
    """Path of a locally cached YuNet ONNX, if any (used to upgrade the local backend)."""
    for p in (os.environ.get("PARALLAX_YUNET"),
              os.path.join(os.path.expanduser("~"), ".cache", "parallax", _YUNET_NAME)):
        if p and os.path.isfile(p):
            return p
    return None


# --- irreversible blurring -----------------------------------------------------
def _mosaic(region: np.ndarray, strength: float) -> np.ndarray:
    """Irreversibly destroy detail: block-average the region, soften the block means, then
    rebuild at full size with nearest neighbours. No high-frequency data survives."""
    h, w = region.shape[:2]
    short = min(h, w)
    block = int(round(short * _PIXEL_FRACTION * strength))
    block = int(np.clip(block, 2, max(2, short // 3)))
    small = cv2.resize(region, (max(1, w // block), max(1, h // block)),
                       interpolation=cv2.INTER_AREA)
    if small.shape[0] > 1 and small.shape[1] > 1:
        small = cv2.GaussianBlur(small, (3, 3), 0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def blur_regions(image: np.ndarray, boxes: list, strength: float = 1.0) -> np.ndarray:
    """Return copy with each box irreversibly blurred/pixelated (pad boxes ~15%).

    ``boxes`` are ``[x0, y0, x1, y1]`` sequences (or dicts with a ``box`` key). ``strength``
    scales the mosaic block size (>1 stronger, <1 lighter). The input is never modified and
    pixels outside the padded boxes are copied unchanged.
    """
    img = _as_rgb_u8(image)
    out = np.array(img, copy=True)
    if strength is None or strength <= 0 or not boxes:
        return out
    h, w = img.shape[:2]
    for item in boxes:
        x0, y0, x1, y1 = _pad_clip(_box_xyxy(item), w, h)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        out[y0:y1, x0:x1] = _mosaic(img[y0:y1, x0:x1], float(strength))
    return out


# --- CPU / local detection ------------------------------------------------------
_cascades: dict[str, cv2.CascadeClassifier] = {}


def _cascade(name: str) -> cv2.CascadeClassifier:
    if name not in _cascades:
        path = os.path.join(cv2.data.haarcascades, name)
        casc = cv2.CascadeClassifier(path)
        if casc.empty():
            raise RuntimeError(f"could not load cascade {path}")
        _cascades[name] = casc
    return _cascades[name]


def _haar_pass(gray: np.ndarray, name: str, scale: float, neighbors: int,
               min_size: tuple[int, int]) -> list[tuple[float, float, float, float]]:
    rects = _cascade(name).detectMultiScale(gray, scaleFactor=scale, minNeighbors=neighbors,
                                           minSize=min_size)
    if isinstance(rects, tuple):  # some OpenCV builds return (rects, levels, weights) — or ()
        rects = rects[0] if rects else np.empty((0, 4))
    rects = np.asarray(rects).reshape(-1, 4)
    return [(float(r[0]), float(r[1]), float(r[0] + r[2]), float(r[1] + r[3])) for r in rects]


def _verify_face(gray: np.ndarray, box, fallback: bool) -> float:
    """Re-run the cascade on a small crop around the detection (native scale, tight minSize).

    Confirms the face is re-detected in isolation and yields a usable confidence score; the
    crop pass is cheap because its minimum size is bound to the detected face size.
    """
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx0, cy0 = max(0, int(x0 - 0.5 * w)), max(0, int(y0 - 0.5 * h))
    cx1 = min(gray.shape[1], int(x1 + 0.5 * w) + 1)
    cy1 = min(gray.shape[0], int(y1 + 0.5 * h) + 1)
    crop = gray[cy0:cy1, cx0:cx1]
    base = 0.70 - (0.15 if fallback else 0.0)
    if crop.shape[0] < 24 or crop.shape[1] < 24:
        return base
    side = max(20, int(0.45 * h))
    hits = _haar_pass(crop, "haarcascade_frontalface_alt2.xml", 1.05, 4, (side, side))
    local = (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)
    if any(_iou(local, b) > 0.4 for b in hits):
        return 0.95 - (0.15 if fallback else 0.0)
    return base


def _detect_faces_haar(gray: np.ndarray) -> list[dict]:
    """alt2 cascade (low false-positive rate) as primary; default cascade as recall fallback."""
    boxes = _haar_pass(gray, "haarcascade_frontalface_alt2.xml", _HAAR_SCALE, _HAAR_NEIGHBORS,
                       _HAAR_MIN_SIZE)
    fallback = not boxes
    if fallback:
        boxes = _haar_pass(gray, "haarcascade_frontalface_default.xml", _HAAR_SCALE,
                          _HAAR_NEIGHBORS, _HAAR_MIN_SIZE)
    return [{"label": "face", "box": list(b),
             "score": _verify_face(gray, b, fallback)} for b in boxes]


def _yunet_detections(bgr: np.ndarray, model_path: str) -> list[dict]:
    """Shared YuNet inference (OpenCV Zoo model): boxes in [x0,y0,x1,y1] + score per face.

    The model wants input strides of 32, so frames are replicated-padded to the next
    multiple of 32 on the bottom/right; boxes are unaffected by that padding.
    """
    h, w = bgr.shape[:2]
    ph, pw = ((h + 31) // 32) * 32, ((w + 31) // 32) * 32
    det = cv2.FaceDetectorYN.create(model_path, "", (pw, ph), score_threshold=_YUNET_SCORE,
                                    nms_threshold=0.3, top_k=5000)
    det.setInputSize((pw, ph))
    if (ph, pw) != (h, w):
        bgr = cv2.copyMakeBorder(bgr, 0, ph - h, 0, pw - w, cv2.BORDER_REPLICATE)
    _, faces = det.detect(bgr)
    if faces is None:
        return []
    return [{"label": "face",
             "box": [float(f[0]), float(f[1]), float(f[0] + f[2]), float(f[1] + f[3])],
             "score": float(f[14])} for f in np.atleast_2d(faces)]


def _detect_faces_yunet_local(rgb: np.ndarray, model_path: str) -> list[dict]:
    """YuNet via OpenCV when a model file is already available locally (no download here)."""
    return _yunet_detections(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), model_path)


def _detect_plates_haar_like(rgb: np.ndarray) -> list[dict]:
    """Plate heuristic: bright, horizontally-stroked rectangles with dense vertical edges.

    Plates are high-contrast rectangles with many strong vertical (character) edges; this
    filters contour blobs by aspect, extent, brightness and edge density. Deliberately
    conservative — precision matters more than recall for anonymisation.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    stroke = (np.abs(gx) > 2.0 * (np.abs(gy) + 1e-6)) & (np.abs(gx) > 40)
    mask = (stroke * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
    dets = []
    for cnt in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw < 36 or ch < 10 or not 1.7 <= cw / max(ch, 1) <= 7.5:
            continue
        # a plate is a small object in the view; reject region-sized blobs
        # (textured walls/skies of strong vertical edges otherwise match)
        if cw * ch > 0.20 * gray.size:
            continue
        # edge masks are sparse by nature, so the extent bar is low; brightness + density
        # carry the precision weight instead
        if cv2.contourArea(cnt) / float(cw * ch) < 0.12:
            continue
        win = mask[y:y + ch, x:x + cw]
        density = float(win.mean()) / 255.0
        if density < 0.18 or float(gray[y:y + ch, x:x + cw].mean()) < 110:
            continue
        dets.append({"label": "plate", "box": [x, y, x + cw, y + ch],
                     "score": float(min(0.95, 0.4 + density))})
    return dets


def _detect_opencv(rgb: np.ndarray) -> list[dict]:
    """OpenCV detection on at most _MAX_DETECT_SIDE long side; boxes mapped back to full size."""
    h, w = rgb.shape[:2]
    scale = min(1.0, _MAX_DETECT_SIDE / float(max(h, w)))
    if scale < 1.0:
        det_rgb = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))),
                             interpolation=cv2.INTER_AREA)
    else:
        det_rgb = rgb
    gray = cv2.cvtColor(det_rgb, cv2.COLOR_RGB2GRAY)
    faces = _detect_faces_haar(gray)
    if scale < 1.0:
        inv = 1.0 / scale
        for d in faces:
            d["box"] = [c * inv for c in d["box"]]
    plates = _detect_plates_haar_like(rgb)  # cheap; run at full resolution
    return _nms_by_label(faces + plates)


def _detect_local(rgb: np.ndarray) -> list[dict]:
    model = local_model_path()
    if model is not None:
        try:
            faces = _detect_faces_yunet_local(rgb, model)
            return _nms_by_label(faces + _detect_plates_haar_like(rgb))
        except cv2.error as e:  # broken/foreign model file — never skip anonymisation
            warnings.warn(f"parallax.blur: local YuNet model unusable ({e}); using Haar cascade")
    return _detect_opencv(rgb)


# --- Modal detection -----------------------------------------------------------
def _detect_faces_modal(rgb: np.ndarray) -> list[dict]:
    """Strong YuNet detector on a Modal GPU; weights cached in the parallax-weights volume."""
    import modal

    gpu = _MODAL_GPU.get((os.environ.get("PARALLAX_GPU") or "T4").strip(), "T4")
    volume = modal.Volume.from_name("parallax-weights", create_if_missing=True)
    image = (modal.Image.debian_slim(python_version="3.13")  # match the caller's interpreter
             .pip_install("numpy", "opencv-python-headless")
             .add_local_python_source("parallax"))

    app = modal.App("parallax-blur", image=image)

    @app.function(serialized=True, gpu=gpu, timeout=540, volumes={"/weights": volume})
    def _yunet_faces(png: bytes) -> list[list[float]]:
        import urllib.request
        from pathlib import Path

        from parallax.blur import _yunet_detections

        path = Path("/weights") / _YUNET_NAME
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(_YUNET_URL, path)
            try:
                volume.commit()  # persist for later runs; a miss only costs a re-download
            except Exception:
                pass
        buf = np.frombuffer(png, np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("could not decode frame")
        return [[d["box"][0], d["box"][1], d["box"][2], d["box"][3], d["score"]]
                for d in _yunet_detections(bgr, str(path))]

    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("could not encode frame for Modal")
    with app.run():
        rows = _yunet_faces.remote(buf.tobytes())
    return [{"label": "face", "box": r[:4], "score": r[4]} for r in rows]


# --- backend plumbing ----------------------------------------------------------
def _has_local_cuda() -> bool:
    try:
        import torch  # noqa: F401  (optional dependency)
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _modal_configured() -> bool:
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    return os.path.isfile(os.path.join(os.path.expanduser("~"), ".modal.toml"))


def _resolve_backend(backend: str) -> str:
    if backend not in ("auto", None, "", "cpu", "local", "modal"):
        raise ValueError(f"unknown backend {backend!r} (use 'auto', 'cpu', 'local' or 'modal')")
    if backend in ("auto", None, ""):
        if _has_local_cuda():
            return "local"
        if _modal_configured():
            return "modal"
        return "cpu"
    return backend


def _detect(rgb: np.ndarray, backend: str) -> list[dict]:
    if backend == "modal":
        try:
            faces = _detect_faces_modal(rgb)
            return _nms_by_label(faces + _detect_plates_haar_like(rgb))
        except Exception as e:  # network, budget, quota... anonymisation must still happen
            warnings.warn(f"parallax.blur: Modal detection failed ({e}); falling back to OpenCV")
            return _detect_opencv(rgb)
    return _detect_local(rgb)


# --- public API -----------------------------------------------------------------
def detect_sensitive(image: np.ndarray, backend: str = "auto") -> list[dict]:
    """Return [{'label': 'face'|'plate', 'box': [x0,y0,x1,y1], 'score': float}] for RGB image."""
    rgb = _as_rgb_u8(image)
    return _detect(rgb, _resolve_backend(backend))


def blur_sensitive(image: np.ndarray, backend: str = "auto") -> tuple[np.ndarray, list[dict]]:
    """detect + blur. Returns (blurred image, detections)."""
    rgb = _as_rgb_u8(image)
    dets = _detect(rgb, _resolve_backend(backend))
    return blur_regions(rgb, [d["box"] for d in dets]), dets
