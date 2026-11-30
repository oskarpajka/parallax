"""3DGS training/rendering on a Modal GPU (GPU type from env PARALLAX_GPU, default T4).

The heavy lifting is parallax.splat_gsplat (gsplat + torch CUDA). The Modal image is a
CUDA devel base so gsplat can JIT-compile its CUDA kernels; the compiled extension is
warmed into the image at build time (first `import gsplat` compiles it into
~/.cache/torch_extensions), so training runs never pay the compile cost.

Call warm_image() once (no GPU needed) to build the image before the first train run.
"""
from __future__ import annotations

import os

import numpy as np

_MODAL_GPU = {"T4": "T4", "L4": "L4", "A10G": "A10G", "A100": "A100-40GB", "A100-40GB": "A100-40GB",
              "A100-80GB": "A100-80GB", "L40S": "L40S", "H100": "H100"}

# torch and the CUDA base image must agree on the CUDA version (gsplat compiles against
# torch's bundled headers): cu126 wheels <-> nvidia/cuda:12.6.3-devel.
_TORCH = "torch==2.7.1"
_TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
_CUDA_BASE = "nvidia/cuda:12.6.3-devel-ubuntu22.04"
_GSPLAT = "gsplat==1.5.3"


def _gpu() -> str:
    return _MODAL_GPU.get((os.environ.get("PARALLAX_GPU") or "T4").strip().upper(), "T4")


def _image():
    import modal
    return (
        modal.Image.from_registry(_CUDA_BASE, add_python="3.13")   # match the caller's interpreter
        .apt_install("g++", "git")
        .pip_install("ninja")
        .pip_install(_TORCH, index_url=_TORCH_INDEX)
        .pip_install("numpy>=2.1,<2.2", "scipy", "packaging", _GSPLAT)
        .run_commands(          # JIT-compile the gsplat CUDA extension into the image
            "python -c 'import gsplat.cuda._backend; print(gsplat.__version__)'",
            # no GPU in the builder: predeclare the archs we may run on
            env={"TORCH_CUDA_ARCH_LIST": "7.5;8.0;8.6;8.9;9.0+PTX"})
        .add_local_python_source("parallax")
    )


def train(images: dict, poses: dict, points: np.ndarray, colors: np.ndarray,
          iters: int = 2000, max_gaussians: int = 300_000, sh_degree: int = 3,
          val_images: dict | None = None) -> dict:
    """Train 3DGS on a Modal GPU. Returns the gaussian dict of parallax.splat_gsplat.train."""
    import modal

    timeout = int(os.environ.get("SPLAT_TIMEOUT", 600))
    app = modal.App("parallax-splat", image=_image())

    @app.function(serialized=True, gpu=_gpu(), timeout=timeout)
    def _train(images, poses, points, colors, iters, max_gaussians, sh_degree, val_images, budget):
        from parallax.splat_gsplat import train as train_gsplat
        g = train_gsplat(images, poses, points, colors, iters=iters,
                         max_gaussians=max_gaussians, sh_degree=sh_degree,
                         time_budget_s=budget, verbose=True, val_images=val_images)
        keys = ("xyz", "rgb", "opacity", "scales", "rots", "bg", "sh", "sh_degree",
                "psnr", "val_psnr")
        return {k: v for k, v in g.items() if k in keys}

    with app.run():
        return _train.remote(images, poses, np.asarray(points, np.float32),
                             np.asarray(colors), int(iters), int(max_gaussians),
                             int(sh_degree), val_images, float(timeout) * 0.8)


def render(g: dict, pose, bg: np.ndarray) -> np.ndarray:
    """Render the gaussians from pose on a Modal GPU. Returns float HxWx3 in [0, 1]."""
    import modal

    app = modal.App("parallax-splat", image=_image())

    @app.function(serialized=True, gpu=_gpu(), timeout=600)
    def _render(g, pose, bg):
        from parallax.splat_gsplat import render as render_gsplat
        return render_gsplat(g, pose, bg)

    with app.run():
        return _render.remote(g, pose, np.asarray(bg, np.float32))


def warm_image() -> str:
    """Build the Modal image (base pull, torch, gsplat JIT compile) without a GPU.

    Run once per image definition before the first training run so the (long) build
    does not eat into a training timeout. Subsequent runs reuse the cached image.
    """
    import modal

    app = modal.App("parallax-splat-warm", image=_image())

    @app.function(serialized=True, timeout=1800)
    def _noop():
        import gsplat
        import torch
        return f"gsplat {gsplat.__version__} / torch {torch.__version__}"

    with app.run():
        return _noop.remote()
