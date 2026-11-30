"""Static background extraction (CPU): remove people/cars by robust temporal statistics.

Method
------
`extract_background` picks, for every pixel, the temporally *consistent* colour:

1.  Optional de-jitter: a gated phase-correlation estimate of each frame's global shift
    relative to the first frame (tripod shake). Frames whose estimated shift is confidently
    non-zero are resampled back into the reference frame.
2.  De-drift: a robust per-frame, per-channel brightness offset (median over a subsampled
    grid) is subtracted, so slow exposure/gain changes do not smear the per-pixel statistics.
    The output is the scene at the sequence's median exposure.
3.  Per-pixel mode: values are dropped into 16-wide histogram bins; the winning bin is the
    one with the most samples in its 3-bin neighbourhood (smoothing keeps noisy clusters
    that straddle a bin edge together). The output is the median of the samples inside that
    neighbourhood.

A plain temporal median fails when an object owns the majority of frames (a parked car);
the mode wins instead, because the background is the value that repeats, while transient
objects change shade or position. The final median over the winning window keeps the
result stable under sensor noise. All work is vectorised NumPy and processed in row blocks
so peak memory stays bounded for large streams.
"""
from __future__ import annotations

import numpy as np

__all__ = ["extract_background", "foreground_mask"]

_BIN = 16          # histogram bin width (in intensity units) for the temporal mode vote
_MIN_SHIFT = 0.5    # px: estimated jitter below this is treated as a steady camera
_MAX_SHIFT = 8.0    # px: larger (or low-confidence) shift estimates are ignored as unreliable
_ALIGN_CONF = 0.15  # minimum normalised phase-correlation peak to trust an alignment
_SENTINEL = 1e6    # parks non-window samples past the end of the sorted stack
_BLOCK_SAMPLES = 1 << 24   # ~16M samples per row block, bounds peak memory
_DRIFT_GRID = 20_000       # target subsampled pixels for the drift estimate


def extract_background(images: list[np.ndarray], *, align: bool = True) -> np.ndarray:
    """images: list of HxWx3 uint8 RGB from ONE fixed camera over time. Return HxWx3 uint8 static scene
    with transient objects removed. Must tolerate slight global brightness drift and small jitter."""
    if not images:
        raise ValueError("extract_background needs at least one frame")
    frames: list[np.ndarray] = []
    for f in images:
        a = np.asarray(f)
        if a.ndim != 3 or a.shape[-1] != 3:
            raise ValueError(f"expected an HxWx3 RGB frame, got shape {a.shape}")
        frames.append(a)
    h, w = frames[0].shape[:2]
    if any(f.shape != frames[0].shape for f in frames):
        raise ValueError("all frames must have the same shape")

    if align and len(frames) >= 2 and min(h, w) >= 32:
        frames = _align_frames(frames)
    drift = _drift_offsets(frames)  # (n, 3) robust per-frame brightness offset

    out = np.empty((h, w, 3), np.uint8)
    rows_per_block = max(1, _BLOCK_SAMPLES // max(1, len(frames) * w * 3))
    for r0 in range(0, h, rows_per_block):
        r1 = min(h, r0 + rows_per_block)
        out[r0:r1] = _mode_median_block(frames, drift, r0, r1)
    return out


def foreground_mask(image: np.ndarray, background: np.ndarray, *, threshold: int = 30) -> np.ndarray:
    """Return HxW bool mask of pixels that differ from background (moving objects).

    A robust global offset (median signed difference) is removed first so a slight exposure
    difference between the live frame and the stored background does not flag the whole
    frame; a pixel is foreground when any channel deviates by more than `threshold`.
    """
    img = np.asarray(image)
    bg = np.asarray(background)
    if img.ndim != 3 or img.shape[-1] != 3 or bg.shape != img.shape:
        raise ValueError(f"image/background must be matching HxWx3 frames, got {img.shape} vs {bg.shape}")
    diff = img.astype(np.float32) - bg.astype(np.float32)
    diff -= np.median(diff)  # tolerate a small global exposure shift
    return np.abs(diff).max(axis=2) > threshold


# --------------------------------------------------------------------------- internals

def _drift_offsets(frames: list[np.ndarray]) -> np.ndarray:
    """Robust per-frame, per-channel brightness offset vs. the per-pixel temporal median."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    stride = max(1, int(round((h * w / _DRIFT_GRID) ** 0.5)))
    sub = np.stack([np.asarray(f, np.float32)[::stride, ::stride] for f in frames])
    med = np.median(sub, axis=0)  # per-pixel median: unaffected by movers < 50% coverage
    return np.median((sub - med).reshape(n, -1, 3), axis=1)  # (n, 3)


def _mode_median_block(frames: list[np.ndarray], drift: np.ndarray, r0: int, r1: int) -> np.ndarray:
    """Temporal mode (then windowed median) for one band of rows; drift-corrected values."""
    n = len(frames)
    x = np.stack([f[r0:r1] for f in frames]).astype(np.float32)   # (n, rows, w, 3)
    rows, w = x.shape[1:3]
    xv = x.reshape(n, rows * w, 3)
    xv -= drift[:, None, :]
    np.clip(xv, 0, 255, out=xv)
    xf = xv.reshape(n, -1)                                        # (n, p) channel-interleaved
    p = xf.shape[1]

    bins = (xf * (1.0 / _BIN)).astype(np.uint8)                    # 0..15
    counts = np.empty((_BIN, p), np.int32)
    for b in range(_BIN):
        counts[b] = (bins == b).sum(axis=0)
    padded = np.zeros((_BIN + 2, p), np.int32)
    padded[1:-1] = counts
    votes = padded[:-2] + padded[1:-1] + padded[2:]               # vote over bins b-1..b+1
    dense = votes.argmax(axis=0)                                  # winning bin per pixel

    lo = (dense - 1) * _BIN
    hi = (dense + 2) * _BIN
    window = (xf >= lo) & (xf < hi)                               # 3-bin neighbourhood
    k = window.sum(axis=0)                                        # >=1: the winning bin is non-empty

    ordered = np.where(window, xf, _SENTINEL)                     # non-window samples park at the end
    ordered.sort(axis=0)
    cols = np.arange(p)
    med = 0.5 * (ordered[(k - 1) // 2, cols] + ordered[k // 2, cols])
    return np.rint(med).clip(0, 255).astype(np.uint8).reshape(rows, w, 3)


def _align_frames(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Estimate each frame's global shift vs. frame 0 (phase correlation) and warp back the
    confidently non-zero ones. Frames whose peak is weak or whose shift is implausibly
    large are left untouched rather than resampled on a guess."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    gray = np.stack([np.asarray(f, np.float32).mean(axis=2) for f in frames])
    gray -= gray.mean(axis=(1, 2), keepdims=True)
    win = (np.hanning(h)[:, None] * np.hanning(w)[None, :]).astype(np.float32)
    gray *= win  # suppress edge wrap-around in the correlation

    spec = np.fft.rfft2(gray, axes=(1, 2))
    cross = spec[0] * np.conj(spec)
    cross /= np.maximum(np.abs(cross), 1e-12)
    corr = np.fft.irfft2(cross, s=(h, w), axes=(1, 2))

    flat = corr.reshape(n, -1)
    pk = flat.argmax(axis=1)
    peaks = flat[np.arange(n), pk]
    py, px = np.divmod(pk, w)
    py = np.where(py > h // 2, py - h, py)  # wrap to signed shifts
    px = np.where(px > w // 2, px - w, px)

    out = list(frames)
    for i in range(1, n):
        if peaks[i] < _ALIGN_CONF:
            continue
        y, x = int(py[i]), int(px[i])
        b = corr[i, y, x]
        a, c = corr[i, (y - 1) % h, x], corr[i, (y + 1) % h, x]
        den = a - 2.0 * b + c
        dy = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
        a, c = corr[i, y, (x - 1) % w], corr[i, y, (x + 1) % w]
        den = a - 2.0 * b + c
        dx = 0.5 * (a - c) / den if abs(den) > 1e-9 else 0.0
        sy, sx = py[i] + dy, px[i] + dx
        if (abs(sy) < _MIN_SHIFT and abs(sx) < _MIN_SHIFT) or abs(sy) > _MAX_SHIFT or abs(sx) > _MAX_SHIFT:
            continue
        out[i] = _warp(frames[i], -sy, -sx)  # peak is where the content moved to; warp it back
    return out


def _warp(img: np.ndarray, sy: float, sx: float) -> np.ndarray:
    """Bilinear resample out(y, x) = img(y + sy, x + sx) with edge replication."""
    h, w = img.shape[:2]
    ys = np.arange(h, dtype=np.float64) + sy
    xs = np.arange(w, dtype=np.float64) + sx
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    fy = (ys - y0).astype(np.float32)[:, None, None]
    fx = (xs - x0).astype(np.float32)[None, :, None]
    y0, y1 = np.clip(y0, 0, h - 1), np.clip(y0 + 1, 0, h - 1)
    x0, x1 = np.clip(x0, 0, w - 1), np.clip(x0 + 1, 0, w - 1)
    top = (1 - fx) * img[y0][:, x0] + fx * img[y0][:, x1]
    bot = (1 - fx) * img[y1][:, x0] + fx * img[y1][:, x1]
    return ((1 - fy) * top + fy * bot).astype(np.float32)
