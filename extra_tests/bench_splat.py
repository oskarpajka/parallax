"""Splat-trainer quality bench: train on 5 synth cams (320x240), report PSNR on held-out cam3.

Run on a Modal GPU (same setup as tests/test_splat.py::test_modal_quality):

    pmodal --minutes 15 -- python extra_tests/bench_splat.py [iters] [max_gaussians] [backend] [sh_degree]

Only uses the public train_splats signature (unknown kwargs are filtered out), so runs
are comparable across trainer versions. Prints BENCH lines with held-out PSNR (CPU
rasterizer), gaussian count, ply size and wall time.
"""
import inspect
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from synth import cameras, render, scene_points  # noqa: E402

from parallax.splat import render_splats, train_splats  # noqa: E402
from parallax.splat_io import read_splat_ply  # noqa: E402


def psnr(a, b):
    m = np.mean((a.astype(float) - b) ** 2)
    return 10 * np.log10(255 ** 2 / max(m, 1e-9))


def _colors(pts, cam, img):
    uvw = (cam.K @ (cam.R @ pts.T + cam.t[:, None])).T
    uv = np.clip((uvw[:, :2] / uvw[:, 2:]).astype(int), 0, [cam.width - 1, cam.height - 1])
    return img[uv[:, 1], uv[:, 0]]


def main():
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    max_g = int(sys.argv[2]) if len(sys.argv) > 2 else 300_000
    backend = sys.argv[3] if len(sys.argv) > 3 else "modal"
    sh_degree = int(sys.argv[4]) if len(sys.argv) > 4 else 3

    cams = cameras(6, 320, 240)
    imgs = {c.cam_id: render(c) for c in cams}
    pts = scene_points(8000)
    train = {c.cam_id: c for c in cams if c.cam_id != "cam3"}
    colors = _colors(pts, cams[2], imgs["cam2"])

    kw = dict(iters=iters, backend=backend, max_gaussians=max_g, sh_degree=sh_degree)
    kw = {k: v for k, v in kw.items() if k in inspect.signature(train_splats).parameters}

    out = str(Path(tempfile.gettempdir()) / "bench_splat.ply")
    t0 = time.time()
    train_splats({k: imgs[k] for k in train}, train, pts, colors, out, **kw)
    dt = time.time() - t0

    g = read_splat_ply(out)
    r = render_splats(out, cams[3], backend="cpu")
    p = psnr(r, imgs["cam3"])
    print(f"BENCH iters={iters} max_gaussians={max_g} backend={backend} sh={sh_degree}")
    print(f"BENCH held-out PSNR {p:.2f} dB (cam3, CPU rasterizer)")
    print(f"BENCH N={len(g['xyz'])} ply={Path(out).stat().st_size / 1e6:.1f} MB wall={dt:.0f}s")
    if (v := getattr(train_splats, "_last", None)):
        print(f"BENCH extra {v}")


if __name__ == "__main__":
    main()
