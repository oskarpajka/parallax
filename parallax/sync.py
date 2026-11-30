"""Frame time sync (CPU). Groups frames from several cameras into near-simultaneous sets.

- ``align`` clusters frames captured around the same instant into groups: one frame per
  camera, every member within ``tolerance_s`` of the group's median timestamp, no frame
  used twice, groups sorted by time.
- ``estimate_clock_offsets`` recovers per-camera clock/latency offsets by correlating
  image-change signals (mean brightness and frame-to-frame change) between each camera
  and the first camera.

Pure Python + numpy, no GPU/network/filesystem: works identically on Windows, macOS and
Linux.
"""
from __future__ import annotations

import numpy as np

from parallax.types import Frame

__all__ = ["align", "estimate_clock_offsets"]

# Slack when comparing frame times to the median, so exact ties/rounding never reject
# a frame that sits exactly tolerance_s away.
_TIME_EPS = 1e-9

# Minimum peak correlation for an offset estimate to be trusted (below this the signals
# share no detectable events and the offset is reported as 0.0).
_MIN_CORR = 0.25


# ---------------------------------------------------------------------------
# Grouping


def align(frames_by_cam: dict[str, list[Frame]], tolerance_s: float = 0.5) -> list[dict[str, Frame]]:
    """Return groups (dict cam_id -> Frame), one frame per camera, each frame within tolerance_s of the group
    median time, sorted by time, no frame used twice. Cameras missing in a window are omitted from that group;
    only groups with >= 2 cameras are returned."""
    if tolerance_s < 0:
        raise ValueError("tolerance_s must be non-negative")

    events: list[tuple[float, str, Frame]] = []
    for cam_id, frames in frames_by_cam.items():
        for f in frames:
            events.append((float(f.t), cam_id, f))
    # Deterministic order: by capture time, then camera id.
    events.sort(key=lambda e: (e[0], e[1]))
    n = len(events)

    used: set[int] = set()  # id() of frames already assigned to a group
    groups: list[dict[str, Frame]] = []

    for i in range(n):
        t_seed, cam_seed, f_seed = events[i]
        if id(f_seed) in used:
            continue

        members = {cam_seed: f_seed}
        times = [t_seed]
        member_ids = [id(f_seed)]

        # Sweep forward from the seed. A frame further than 2*tolerance_s from the seed
        # can never be within tolerance_s of the median of a group that contains the
        # seed (the group spread would exceed 2*tolerance_s), so the scan is bounded.
        window_end = t_seed + 2.0 * tolerance_s
        j = i + 1
        while j < n and events[j][0] <= window_end:
            t_j, cam_j, f_j = events[j]
            j += 1
            if id(f_j) in used or cam_j in members:
                continue
            cand = times + [t_j]
            med = float(np.median(cand))
            if max(abs(t - med) for t in cand) <= tolerance_s + _TIME_EPS:
                members[cam_j] = f_j
                times.append(t_j)
                member_ids.append(id(f_j))

        if len(members) >= 2:
            used.update(member_ids)
            groups.append(members)

    groups.sort(key=lambda g: float(np.median([f.t for f in g.values()])))
    return groups


# ---------------------------------------------------------------------------
# Clock offset estimation


def estimate_clock_offsets(frames_by_cam: dict[str, list[Frame]], max_lag_s: float = 30.0) -> dict[str, float]:
    """Estimate per-camera latency offset (s) relative to the first camera from image-change signals
    (e.g. global brightness/motion events). Return {cam_id: offset}; first camera 0.0."""
    cam_ids = list(frames_by_cam.keys())
    if not cam_ids:
        return {}

    ref_id = cam_ids[0]
    ref_signals = _signals(frames_by_cam[ref_id])

    offsets = {ref_id: 0.0}
    for cam_id in cam_ids[1:]:
        lag, score = _best_offset(ref_signals, _signals(frames_by_cam[cam_id]), max_lag_s)
        offsets[cam_id] = lag if score >= _MIN_CORR else 0.0
    return offsets


def _signals(frames: list[Frame]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-camera change signals: name -> (times, values), both 1-D, times strictly increasing.

    ``brightness`` is the mean image brightness per frame. ``change`` is the mean absolute
    difference between consecutive frames, stamped at the midpoint of their timestamps, and
    captures motion events that preserve mean brightness.
    """
    frames = sorted(frames, key=lambda f: float(f.t))
    n = len(frames)
    if n == 0:
        return {}

    ts = np.array([float(f.t) for f in frames])
    bright = np.empty(n)
    change = np.empty(max(n - 1, 0))
    prev: np.ndarray | None = None
    change_valid = n >= 2
    for i, f in enumerate(frames):
        cur = _sample(f.image)
        bright[i] = float(cur.mean())
        if i > 0:
            if prev is not None and prev.shape == cur.shape:
                change[i - 1] = float(np.abs(cur - prev).mean())
            else:
                change_valid = False
        prev = cur

    out = {"brightness": _dedupe(ts, bright)}
    if change_valid:
        mid = 0.5 * (ts[1:] + ts[:-1])
        out["change"] = _dedupe(mid, change)
    return out


def _sample(image: np.ndarray, max_side: int = 256) -> np.ndarray:
    """Strided subsample of an image as float64, capping the per-frame cost for large frames."""
    a = np.asarray(image)
    if a.ndim == 2:
        a = a[:, :, None]
    h, w = a.shape[:2]
    sy = max(1, h // max_side)
    sx = max(1, w // max_side)
    return np.asarray(a[::sy, ::sx], dtype=np.float64)


def _dedupe(ts: np.ndarray, vs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average values that share a timestamp so that times are strictly increasing (np.interp input)."""
    if ts.size == 0:
        return ts, vs
    ut, inv = np.unique(ts, return_inverse=True)
    if ut.size == ts.size:
        return ut, vs
    sums = np.zeros(ut.size)
    np.add.at(sums, inv, vs)
    counts = np.zeros(ut.size)
    np.add.at(counts, inv, 1.0)
    return ut, sums / counts


def _best_offset(ref: dict[str, tuple[np.ndarray, np.ndarray]],
                 cam: dict[str, tuple[np.ndarray, np.ndarray]],
                 max_lag_s: float) -> tuple[float, float]:
    """Best (lag_s, peak_correlation) over the signals the two cameras share."""
    best_lag, best_score = 0.0, -np.inf
    for name in sorted(set(ref) & set(cam)):
        lag, score = _xcorr_lag(ref[name], cam[name], max_lag_s)
        if score > best_score:
            best_lag, best_score = lag, score
    return best_lag, best_score


def _xcorr_lag(ref: tuple[np.ndarray, np.ndarray],
               cam: tuple[np.ndarray, np.ndarray],
               max_lag_s: float) -> tuple[float, float]:
    """Lag (s) maximizing normalized cross-correlation of the two series.

    The cam signal is compared as ``cam(t + lag) ~ ref(t)``, so a positive lag means the
    camera sees shared events that much later than the reference camera.
    """
    (rt, rv), (ct, cv) = ref, cam
    if rt.size < 2 or ct.size < 2:
        return 0.0, -np.inf

    lo = max(float(rt[0]), float(ct[0]))
    hi = min(float(rt[-1]), float(ct[-1]))
    span = hi - lo
    if span <= 0:
        return 0.0, -np.inf

    max_lag = min(max_lag_s, 0.25 * span)
    step = _grid_step(rt, ct, span, max_lag)
    grid = np.arange(lo, hi + 0.5 * step, step)
    r = np.interp(grid, rt, rv)
    c = np.interp(grid, ct, cv)
    m = grid.size

    kmax = int(max_lag / step)
    corr = np.full(2 * kmax + 1, -np.inf)
    for k in range(-kmax, kmax + 1):
        if k >= 0:
            a, b = r[: m - k], c[k:]
        else:
            a, b = r[-k:], c[: m + k]
        corr[k + kmax] = _pearson(a, b)

    kb = int(np.argmax(corr))
    if not np.isfinite(corr[kb]):
        return 0.0, -np.inf

    lag = kb - kmax  # in grid steps
    # Parabolic interpolation around the peak for sub-step accuracy.
    if 0 < kb < corr.size - 1:
        y0, y1, y2 = corr[kb - 1], corr[kb], corr[kb + 1]
        den = y0 - 2.0 * y1 + y2
        if den < 0:
            delta = 0.5 * (y0 - y2) / den
            if abs(delta) <= 1.0:
                lag += delta
    return lag * step, float(corr[kb])


def _grid_step(rt: np.ndarray, ct: np.ndarray, span: float, max_lag: float) -> float:
    """Grid step: ~4 samples per median frame interval, bounded so both the grid and the
    lag search stay small on long recordings."""
    intervals = []
    for ts in (rt, ct):
        if ts.size >= 2:
            d = float(np.median(np.diff(ts)))
            if d > 0:
                intervals.append(d)
    base = min(intervals) if intervals else max(span / 100.0, 1e-3)
    return min(max(base / 4.0, span / 100_000.0, max_lag / 1000.0), span / 8.0)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return -np.inf
    a = a - a.mean()
    b = b - b.mean()
    ss = float((a * a).sum() * (b * b).sum())
    if ss <= 0:
        return -np.inf
    return float((a * b).sum() / np.sqrt(ss))
