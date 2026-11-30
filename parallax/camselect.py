"""Harness-independent camera selection (CPU, network only through parallax.grabber).

Given a place's public cameras, pick the subset that maximises overlapping static views:

1. Dedupe: same feed listed twice (same URL up to cache-bust query params, or a discovery
   pipeline that emitted both the camera page and its direct snapshot URL) counts once.
2. Probe: a few frames per camera, grabbed in parallel; nothing is written to disk.
3. Liveness: a camera is *live* only if its frames actually change over time. Frozen
   (identical frames -> stale placeholder or dead CDN entry), looping (exact frame repeats
   after a gap -> recorded feed) and dead sources are dropped.
4. Overlap: static backgrounds from the blurred probe frames (privacy: matching runs on
   blurred images, faces/plates never leave memory unblurred), pairwise SIFT matching with
   a ratio test + RANSAC homography; the inlier count scores how much two cameras see of
   the same scene. Near-duplicate views (the same feed under two names) collapse to one.
5. Greedy subset: start from the strongest pair, repeatedly add the camera with the highest
   summed overlap to the chosen set, capped at max_cams.

Works on Windows/macOS/Linux (pure requests+OpenCV+NumPy, no shell-isms).
"""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import cv2
import numpy as np

from parallax.background import extract_background
from parallax.blur import blur_sensitive
from parallax.grabber import grab_frames
from parallax.types import CameraSource, Frame

__all__ = ["select_cameras", "probe_cameras", "liveness", "overlap_scores", "select_subset"]

_MIN_LIVE_FRAMES = 2        # a camera needs at least this many probe frames to be judged
_MOTION_THRESHOLD = 0.25    # mean abs pixel change below this (0..255) = frozen feed
_MAX_STABLE_SHIFT = 8.0     # px: median global shift above this = moving mount (PTZ)
_MIN_INLIERS = 15           # pairwise RANSAC inliers below this = no useful overlap
_DUP_CORR = 0.985           # background correlation above this = same feed twice
_MATCH_SIDE = 640           # backgrounds are matched at most this wide (speed)
_MIN_CAMS = 2
_KINDS = ("hls", "mjpeg", "snapshot", "youtube", "page")  # kinds grab_frames understands


# --------------------------------------------------------------------------- dedupe

def _norm_url(url: str) -> str:
    """URL identity for dedupe: scheme://host/path with volatile query params dropped."""
    s = urlsplit(str(url))
    keep = [(k, v) for k, v in parse_qsl(s.query) if k not in ("t", "_", "ts", "cache", "rand")]
    return urlunsplit((s.scheme.lower(), (s.netloc or "").lower(), s.path or "/", urlencode(keep), ""))


def dedupe_entries(cams: list[dict]) -> tuple[list[dict], list[str]]:
    """Drop duplicate place entries (same feed URL up to cache-bust params). First wins
    (discovery order is roughly quality order); returns (kept entries, drop reasons)."""
    kept: list[dict] = []
    seen: dict[str, str] = {}
    dropped: list[str] = []
    for i, entry in enumerate(cams):
        cam_id = str(entry.get("id") or entry.get("name") or f"cam{i}")
        key = _norm_url(entry.get("url") or "")
        if key in seen:
            dropped.append(f"{cam_id}: duplicate of {seen[key]}")
            continue
        seen[key] = cam_id
        kept.append(entry)
    return kept, dropped


# --------------------------------------------------------------------------- probe

def probe_cameras(sources: list[CameraSource], frames: int = 5, interval_s: float = 6.0,
                  timeout_s: float = 45.0, max_workers: int = 16) -> dict[str, list[Frame]]:
    """Grab `frames` probe frames per camera in parallel (in memory only). Dead or
    partial cameras are skipped (their verdict is recorded via liveness())."""
    got: dict[str, list[Frame]] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(sources)))) as pool:
        futures = {pool.submit(grab_frames, src, frames, interval_s, timeout_s): src
                   for src in sources}
        for fut, src in futures.items():
            try:
                got[src.cam_id] = fut.result()
            except Exception:  # GrabError keeps partial-frame counts in its message;
                got[src.cam_id] = []  # liveness() records the camera as dead
    return got


# --------------------------------------------------------------------------- liveness

@dataclass
class Liveness:
    verdict: str                  # 'live' | 'dead' | 'partial' | 'frozen' | 'loop' | 'moving'
    detail: str = ""
    frames: int = 0
    motion: float = 0.0           # mean abs change between consecutive frames (0..255)
    score: float = 0.0            # live cameras sort by this (motion, more is livelier)


def _digest(img: np.ndarray) -> bytes:
    return hashlib.md5(np.ascontiguousarray(img).tobytes()).digest()


def _shift(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Estimated global translation between two frames (px), via phase correlation."""
    a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    if a.shape != b.shape or min(a.shape) < 32:
        return 0.0
    try:
        (dx, dy), _ = cv2.phaseCorrelate(a, b)
    except cv2.error:
        return 0.0
    return float(np.hypot(dx, dy))


def liveness(frames: list[Frame]) -> Liveness:
    """Classify a camera's probe sequence. Live = frames actually change; frozen = the
    feed never changes (stale snapshot / placeholder); loop = an earlier frame repeats
    after a gap of >= 2 distinct others (recorded loop; cache flap on slow-refresh feeds
    repeats at gap 1-2 and stays live); moving = the whole view translates (PTZ / loose
    mount); partial = too few frames to trust."""
    if not frames:
        return Liveness("dead", "no frames")
    if len(frames) < _MIN_LIVE_FRAMES:
        return Liveness("partial", f"only {len(frames)} frame(s)", len(frames))

    digests = [_digest(f.image) for f in frames]
    distinct = len(set(digests))
    motion = 0.0
    for a, b in zip(frames, frames[1:]):
        d = np.abs(a.image.astype(np.float32) - b.image.astype(np.float32)).mean()
        motion = max(motion, float(d))
    if distinct == 1 or motion < _MOTION_THRESHOLD:
        return Liveness("frozen", "frames do not change (stale feed)", len(frames), motion)
    shifts = [_shift(a.image, b.image) for a, b in zip(frames, frames[1:])]
    if shifts and float(np.median(shifts)) > _MAX_STABLE_SHIFT:
        return Liveness("moving", f"view translates (median {np.median(shifts):.1f} px)",
                        len(frames), motion)
    if distinct >= 3 and any(digests[i] == digests[j]
                             for i in range(len(digests)) for j in range(i + 3, len(digests))):
        return Liveness("loop", "earlier frame repeats after a gap (recorded loop)",
                        len(frames), motion)
    return Liveness("live", f"motion {motion:.2f}", len(frames), motion, motion)


# --------------------------------------------------------------------------- overlap

def _gray(img: np.ndarray, max_side: int = _MATCH_SIDE) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        g = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return g


def _sift() -> cv2.SIFT:
    return cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.02)


def _pair_inliers(kp1, des1, kp2, des2) -> int:
    """RANSAC-homography inliers between two SIFT descriptions (0 when no geometry)."""
    if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
        return 0
    matches = cv2.BFMatcher().knnMatch(des1, des2, k=2)
    good = [m for m, n in (mn for mn in matches if len(mn) == 2)
            if m.distance < 0.8 * n.distance]
    if len(good) < _MIN_INLIERS:
        return 0
    src = np.float32([kp1[m.queryIdx].pt for m in good])
    dst = np.float32([kp2[m.trainIdx].pt for m in good])
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    return int(mask.sum()) if mask is not None else 0


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two same-shape grayscale arrays (near-duplicate check)."""
    if a.shape != b.shape:
        return -1.0
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    x, y = x - x.mean(), y - y.mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / denom) if denom > 0 else -1.0


def overlap_scores(backgrounds: dict[str, np.ndarray]) -> dict[tuple[str, str], int]:
    """Pairwise RANSAC-homography inlier counts between blurred static backgrounds."""
    sift = _sift()
    feats = {}
    for cid, img in backgrounds.items():
        g = _gray(img)
        kp, des = sift.detectAndCompute(g, None)
        feats[cid] = (kp, des)
    out: dict[tuple[str, str], int] = {}
    ids = sorted(backgrounds)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            out[(a, b)] = _pair_inliers(*feats[a], *feats[b])
    return out


def drop_near_duplicates(backgrounds: dict[str, np.ndarray],
                         scores: dict[tuple[str, str], int]) -> list[str]:
    """Collapse backgrounds that are the same feed under two names (correlation ~1)."""
    dropped: list[str] = []
    ids = sorted(backgrounds)
    grays = {cid: _gray(img, 128) for cid, img in backgrounds.items()}
    for i, a in enumerate(ids):
        if a in dropped:
            continue
        for b in ids[i + 1:]:
            if b in dropped or scores.get((a, b), 0) < _MIN_INLIERS:
                continue
            if _corr(grays[a], grays[b]) > _DUP_CORR:
                dropped.append(b)
    return dropped


# --------------------------------------------------------------------------- selection

def select_subset(scores: dict[tuple[str, str], int], candidates: list[str],
                  max_cams: int) -> list[str]:
    """Greedy densest-overlap subset: start from the strongest pair, then repeatedly add
    the candidate with the highest summed overlap to the chosen cameras."""
    if max_cams < _MIN_CAMS:
        raise ValueError(f"max_cams must be >= {_MIN_CAMS}")

    def s(a: str, b: str) -> int:
        return scores.get((a, b), scores.get((b, a), 0))

    candidates = list(candidates)
    best_pair, best = None, _MIN_INLIERS - 1
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            if s(a, b) > best:
                best, best_pair = s(a, b), (a, b)
    if best_pair is None:
        return []
    chosen = list(best_pair)
    while len(chosen) < max_cams:
        rest = [c for c in candidates if c not in chosen]
        pick, gain = None, _MIN_INLIERS
        for c in rest:
            g = sum(s(c, k) for k in chosen)
            if g > gain:
                pick, gain = c, g
        if pick is None:
            break
        chosen.append(pick)
    return chosen


# --------------------------------------------------------------------------- top level

@dataclass
class Selection:
    cams: list[dict]                        # kept place entries, best-overlap order
    sources: list[CameraSource] = field(default_factory=list)
    report: dict = field(default_factory=dict)


def select_cameras(place: dict, max_cams: int = 8, probe_frames: int = 5,
                   probe_interval_s: float = 6.0, probe_timeout_s: float = 45.0,
                   blur_backend: str = "auto") -> Selection:
    """Pick the live, mutually overlapping subset of a place's cameras (see module doc).

    Returns the kept place entries (in selection order) plus a human-readable report:
    dropped cameras with reasons, liveness verdicts and the pairwise overlap matrix.
    """
    if not isinstance(place, dict) or not place.get("cams"):
        raise ValueError("place needs a non-empty 'cams' list")
    entries, dropped = dedupe_entries(list(place["cams"]))
    sources: list[CameraSource] = []
    for i, entry in enumerate(entries):
        cam_id = str(entry.get("id") or entry.get("name") or f"cam{i}")
        if not entry.get("url"):
            dropped.append(f"{cam_id}: no url")
            continue
        kind = entry.get("kind")
        sources.append(CameraSource(cam_id, str(entry["url"]),
                                    kind=kind if kind in _KINDS else None,
                                    meta={"name": entry.get("name") or cam_id}))

    probed = probe_cameras(sources, probe_frames, probe_interval_s, probe_timeout_s)
    verdicts: dict[str, Liveness] = {cid: liveness(fs) for cid, fs in probed.items()}
    live = [cid for cid, v in verdicts.items() if v.verdict == "live"]
    for cid, v in sorted(verdicts.items()):
        if v.verdict != "live":
            dropped.append(f"{cid}: {v.verdict} ({v.detail})")

    backgrounds: dict[str, np.ndarray] = {}
    for cid in live:
        fs = probed[cid]
        # privacy: probe frames are blurred before anything can leave this function
        bg = extract_background([blur_sensitive(f.image, backend=blur_backend)[0] for f in fs])
        backgrounds[cid] = blur_sensitive(bg, backend=blur_backend)[0]
    if len(backgrounds) < _MIN_CAMS:
        raise RuntimeError(f"only {len(backgrounds)} live camera(s); need >= {_MIN_CAMS}: "
                           + "; ".join(dropped))

    scores = overlap_scores(backgrounds)
    dups = drop_near_duplicates(backgrounds, scores)
    for cid in dups:
        dropped.append(f"{cid}: near-duplicate of another selected camera")
    backgrounds = {cid: bg for cid, bg in backgrounds.items() if cid not in dups}

    chosen = select_subset(scores, sorted(backgrounds), max_cams)
    if len(chosen) < _MIN_CAMS:
        raise RuntimeError(f"no pair of cameras overlaps enough (>= {_MIN_INLIERS} inliers)")

    by_id = {s.cam_id: s for s in sources}
    entry_by_id = {str(e.get("id") or e.get("name") or f"cam{i}"): e
                   for i, e in enumerate(entries)}
    cams = [entry_by_id[c] for c in chosen]
    report = {
        "n_input": len(place["cams"]),
        "n_deduped": len(sources),
        "selected": chosen,
        "dropped": dropped,
        "liveness": {cid: {"verdict": v.verdict, "detail": v.detail,
                           "frames": v.frames, "motion": round(v.motion, 2)}
                     for cid, v in sorted(verdicts.items())},
        "overlap_inliers": {f"{a}|{b}": n for (a, b), n in sorted(scores.items())},
    }
    return Selection(cams, [by_id[c] for c in chosen], report)
