"""Camera pose estimation from static backgrounds.

Backends:
- 'cpu':   classic incremental SfM (OpenCV SIFT + MAGSAC + RANSAC PnP + sparse bundle adjustment),
           runs anywhere (Windows/macOS/Linux), no GPU needed.
- 'local': learned model (VGGT) on the local GPU via torch if available (CUDA, then Apple MPS),
           else falls back to the CPU SfM pipeline.
- 'modal': VGGT on a Modal GPU (GPU type from env PARALLAX_GPU, default T4).
- 'auto':  local CUDA if present, else Modal if configured, else CPU.
"""
from __future__ import annotations

import os

import numpy as np

from parallax.types import PoseResult

_BACKENDS = ("auto", "cpu", "local", "modal")


def _have_local_cuda() -> bool:
    try:
        import torch  # noqa: F401  (optional dependency)
        return torch.cuda.is_available()
    except Exception:
        return False


def _have_local_mps() -> bool:
    try:
        import torch
        return getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    except Exception:
        return False


def _modal_configured() -> bool:
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    return bool(os.environ.exists(os.path.expanduser("~/.modal.toml")))


def estimate_poses(images: dict[str, np.ndarray], backend: str = "auto") -> PoseResult:
    """images: cam_id -> HxWx3 uint8 RGB static background (one per camera, different viewpoints, possibly
    different resolutions). Return poses for every camera it could register (at least 2), with K estimated,
    plus world points/colors. Gauge (similarity) free."""
    if backend not in _BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {_BACKENDS}")
    if not images:
        raise ValueError("estimate_poses needs at least one image")

    if backend == "cpu":
        return _cpu_poses(images)

    if backend == "local":
        if _have_local_cuda() or _have_local_mps():
            from parallax.pose_vggt import estimate_local
            return estimate_local(images)
        return _cpu_poses(images)  # no local GPU: classic SfM on CPU

    if backend == "modal":
        from parallax.pose_vggt import estimate_modal
        return estimate_modal(images)

    # auto
    if _have_local_cuda():
        from parallax.pose_vggt import estimate_local
        return estimate_local(images)
    if _modal_configured():
        from parallax.pose_vggt import estimate_modal
        return estimate_modal(images)
    return _cpu_poses(images)


def _cpu_poses(images: dict[str, np.ndarray]) -> PoseResult:
    from parallax.pose_sfm import estimate_sfm
    return estimate_sfm(images)
