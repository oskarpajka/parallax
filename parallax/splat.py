"""Gaussian splatting of the static scene.
backend='modal': gsplat 3DGS training on a Modal GPU (GPU type from env PARALLAX_GPU).
backend='cpu': small, slow fallback good enough for tests (e.g. point-based init + few iterations).
backend='local': torch - gsplat (CUDA) when installed, else parallax/splat_gpu.py
(CUDA if available, then Apple MPS, then CPU).
backend='auto': local CUDA if present, else Modal, else CPU.

The trained model is a standard INRIA 3DGS .ply (parallax.splat_io, SH degree 0-3
when trained with gsplat); the composite background colour is stored in a
`parallax background r g b` PLY comment so renders reproduce the training images'
uncovered pixels.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from parallax.types import CameraPose

BG_COMMENT = "parallax background {:d} {:d} {:d}"


def _norm_inputs(images, poses, points, colors):
    ids = [i for i in images if i in poses]
    if len(ids) < 1:
        raise ValueError("train_splats: need at least one camera with both image and pose")
    points = np.asarray(points, float)
    colors = np.asarray(colors, float)
    if colors.dtype == np.uint8 or (colors.size and colors.max() > 1.5):
        colors = colors / 255.0
    if len(colors) != len(points):
        raise ValueError(f"train_splats: {len(points)} points but {len(colors)} colors")
    return {i: np.asarray(images[i]) for i in ids}, {i: poses[i] for i in ids}, points, colors


def _write_ply(out_ply: str, g: dict) -> str:
    """Write the standard 3DGS ply plus the background comment (atomically: plyfile
    cannot rewrite a file it has memory-mapped, so write to a temp path and replace)."""
    from plyfile import PlyData
    from parallax.splat_io import write_splat_ply

    out_ply = str(out_ply)
    write_splat_ply(out_ply, g["xyz"], g["rgb"], g["opacity"], g["scales"], g["rots"],
                    sh=g.get("sh"))
    bg = np.clip(np.asarray(g.get("bg", (0, 0, 0)), float) * 255.0 + 0.5, 0, 255).astype(int)
    tmp = out_ply + ".tmp"
    ply = PlyData.read(out_ply)
    ply.comments = [BG_COMMENT.format(int(bg[0]), int(bg[1]), int(bg[2]))]
    ply.write(tmp)
    os.replace(tmp, out_ply)
    return out_ply


def _read_bg(path: str) -> np.ndarray:
    from plyfile import PlyData

    try:
        comments = list(PlyData.read(str(path)).comments or [])
    except Exception:
        comments = []
    for c in comments:
        parts = str(c).split()
        if len(parts) == 5 and parts[:2] == ["parallax", "background"]:
            rgb = np.array([float(x) for x in parts[2:]], float)
            if rgb.size == 3:
                return np.clip(rgb / 255.0, 0.0, 1.0)
    return np.zeros(3)


def train_splats(images: dict[str, np.ndarray], poses: dict[str, CameraPose], points: np.ndarray,
                 colors: np.ndarray, out_ply: str, iters: int = 2000, backend: str = "auto",
                 max_gaussians: int = 300_000, sh_degree: int = 3,
                 val_images: dict[str, np.ndarray] | None = None) -> str:
    """Train and write a standard 3DGS .ply (see parallax.splat_io). Return path.

    images: cam_id -> HxWx3 uint8 RGB training view; poses: cam_id -> CameraPose of the
    same view; points/colors: sparse world points (N,3) with (N,3) uint8/float colors
    used to initialise the splats. iters: optimizer steps. max_gaussians: cap on splat
    count (input points are subsampled, densification stops at the cap). sh_degree:
    0-3 view-dependent color (gsplat backends only; the CPU fallback trains DC color).
    val_images: optional held-out views (cam_id -> image, pose in `poses`) that gsplat
    backends render at the best checkpoint to report a held-out PSNR.
    """
    images, poses, points, colors = _norm_inputs(images, poses, points, colors)
    Path(out_ply).parent.mkdir(parents=True, exist_ok=True)
    backend = (backend or "auto").lower()

    if backend in ("cpu", "numpy"):
        from parallax.splat_np import train as train_np
        g = train_np(images, poses, points, colors, iters=iters, max_gaussians=max_gaussians)
    elif backend == "local":
        g = _train_local(images, poses, points, colors, iters, max_gaussians, sh_degree, val_images)
    elif backend == "modal":
        from parallax.splat_modal import train as train_modal
        g = train_modal(images, poses, points, colors, iters=iters, max_gaussians=max_gaussians,
                        sh_degree=sh_degree, val_images=val_images)
    elif backend == "auto":
        if _torch_cuda():
            g = _train_local(images, poses, points, colors, iters, max_gaussians, sh_degree, val_images)
        elif _modal_available():
            from parallax.splat_modal import train as train_modal
            g = train_modal(images, poses, points, colors, iters=iters, max_gaussians=max_gaussians,
                            sh_degree=sh_degree, val_images=val_images)
        else:
            from parallax.splat_np import train as train_np
            g = train_np(images, poses, points, colors, iters=iters, max_gaussians=max_gaussians)
    else:
        raise ValueError(f"train_splats: unknown backend {backend!r}")

    return _write_ply(out_ply, g)


def _train_local(images, poses, points, colors, iters, max_gaussians, sh_degree, val_images):
    """Local torch backend: gsplat on CUDA when installed, else the hand-written trainer
    (Apple MPS / CPU, and CUDA machines without gsplat)."""
    if _gsplat_cuda():
        from parallax.splat_gsplat import train as train_gsplat
        return train_gsplat(images, poses, points, colors, iters=iters,
                            max_gaussians=max_gaussians, sh_degree=sh_degree,
                            val_images=val_images)
    from parallax.splat_gpu import train as train_gpu
    return train_gpu(images, poses, points, colors, iters=iters, max_gaussians=max_gaussians)


def _torch_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _gsplat_cuda() -> bool:
    try:
        from parallax.splat_gsplat import available
        return available()
    except Exception:
        return False


def _modal_available() -> bool:
    try:
        import modal
        return bool(modal.config.Config.from_file(
            modal.config.get_config_path()).get("token_id", "")) if hasattr(modal, "config") else True
    except Exception:
        return False


def render_splats(ply_path: str, pose: CameraPose, backend: str = "auto") -> np.ndarray:
    """Render HxWx3 uint8 RGB of the splat scene from pose (same convention as types.CameraPose)."""
    from parallax.splat_io import read_splat_ply

    g = read_splat_ply(ply_path)
    bg = _read_bg(ply_path)
    backend = (backend or "auto").lower()

    if backend in ("cpu", "numpy"):
        from parallax.splat_np import rasterize
        img, _ = rasterize(g["xyz"], g["rgb"], g["opacity"], g["scales"], g["rots"], pose, bg,
                           sh=g.get("sh"))
    elif backend == "local":
        if _gsplat_cuda():
            from parallax.splat_gsplat import render as render_gsplat
            img = render_gsplat(g, pose, bg)
        else:
            from parallax.splat_gpu import render
            img = render(g, pose, bg)
    elif backend == "modal":
        from parallax.splat_modal import render as render_modal
        img = render_modal(g, pose, bg)
    elif backend == "auto":
        if _gsplat_cuda():
            from parallax.splat_gsplat import render as render_gsplat
            img = render_gsplat(g, pose, bg)
        elif _torch_cuda():
            from parallax.splat_gpu import render
            img = render(g, pose, bg)
        else:
            from parallax.splat_np import rasterize
            img, _ = rasterize(g["xyz"], g["rgb"], g["opacity"], g["scales"], g["rots"], pose, bg,
                               sh=g.get("sh"))
    else:
        raise ValueError(f"render_splats: unknown backend {backend!r}")
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
