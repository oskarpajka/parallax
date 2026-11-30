"""3DGS training/rendering on a Modal GPU (GPU type from env PARALLAX_GPU, default T4).

The heavy lifting is parallax.splat_gpu (pure torch); this module ships it to Modal,
trains remotely and pickles the resulting gaussians back to the client.
"""
from __future__ import annotations

import os

import numpy as np

_MODAL_GPU = {"T4": "T4", "L4": "L4", "A10G": "A10G", "A100": "A100-40GB", "A100-40GB": "A100-40GB",
              "A100-80GB": "A100-80GB", "L40S": "L40S", "H100": "H100"}


def _gpu() -> str:
    return _MODAL_GPU.get((os.environ.get("PARALLAX_GPU") or "T4").strip().upper(), "T4")


def _image():
    import modal
    return (modal.Image.debian_slim(python_version="3.13")  # match the caller's interpreter
            .pip_install("scipy", "numpy", "torch")
            .add_local_python_source("parallax"))


def train(images: dict, poses: dict, points: np.ndarray, colors: np.ndarray,
          iters: int = 2000, max_gaussians: int = 300_000) -> dict:
    """Train 3DGS on a Modal GPU. Returns the gaussian dict of parallax.splat_gpu.train."""
    import modal

    app = modal.App("parallax-splat", image=_image())

    @app.function(serialized=True, gpu=_gpu(), timeout=int(os.environ.get("SPLAT_TIMEOUT", 600)))
    def _train(images, poses, points, colors, iters, max_gaussians, budget):
        from parallax.splat_gpu import train as train_gpu
        g = train_gpu(images, poses, points, colors, iters=iters, max_gaussians=max_gaussians,
                      time_budget_s=budget, verbose=True)
        return {k: v for k, v in g.items() if k in ("xyz", "rgb", "opacity", "scales", "rots", "bg")}

    with app.run():
        return _train.remote(images, poses, np.asarray(points, np.float32),
                             np.asarray(colors), int(iters), int(max_gaussians),
                             float(os.environ.get("SPLAT_TIMEOUT", 600)) * 0.8)


def render(g: dict, pose, bg: np.ndarray) -> np.ndarray:
    """Render the gaussians from pose on a Modal GPU. Returns float HxWx3 in [0, 1]."""
    import modal

    app = modal.App("parallax-splat", image=_image())

    @app.function(serialized=True, gpu=_gpu(), timeout=600)
    def _render(g, pose, bg):
        from parallax.splat_gpu import render as render_gpu
        return render_gpu(g, pose, bg)

    with app.run():
        return _render.remote(g, pose, np.asarray(bg, np.float32))
