import time
import numpy as np
from parallax.background import extract_background, foreground_mask
from synth import cameras, render, with_movers


def test_removes_movers():
    bg = render(cameras(1, 320, 240)[0])
    r = np.random.default_rng(0)
    frames = [with_movers(bg, r, k=3, frac=0.25) for _ in range(15)]
    out = extract_background(frames)
    assert out.shape == bg.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - bg).mean() < 3.0


def test_brightness_drift_and_noise():
    bg = render(cameras(1, 320, 240)[0]).astype(int)
    r = np.random.default_rng(1)
    frames = [np.clip(with_movers(bg.astype(np.uint8), r) + int(d) + r.normal(0, 3, bg.shape), 0, 255).astype(np.uint8)
              for d in np.linspace(-6, 6, 21)]
    out = extract_background(frames)
    assert np.abs(out.astype(int) - bg).mean() < 4.0


def test_mostly_occluded_pixel_majority():
    bg = render(cameras(1, 160, 120)[0])
    frames = []
    for i in range(20):
        f = bg.copy()
        if i % 5 < 3:   # 60% of frames have a parked-ish blob in the same area but different colours
            f[20:60, 20:60] = (i * 50) % 255
        frames.append(f)
    out = extract_background(frames)
    assert np.abs(out[20:60, 20:60].astype(int) - bg[20:60, 20:60]).mean() < 25


def test_foreground_mask():
    bg = render(cameras(1, 320, 240)[0])
    img = bg.copy(); img[50:100, 60:140] = (255, 0, 0)
    m = foreground_mask(img, bg)
    assert m.shape == bg.shape[:2] and m.dtype == bool
    assert m[55:95, 65:135].mean() > 0.9 and m[150:, :].mean() < 0.05


def test_speed():
    bg = render(cameras(1, 640, 360)[0]); r = np.random.default_rng(2)
    frames = [with_movers(bg, r) for _ in range(30)]
    t = time.time(); extract_background(frames)
    assert time.time() - t < 10
