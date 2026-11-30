"""Gaussian splatting of the static scene.
backend='modal': gsplat/3DGS training on a Modal GPU (GPU type from env PARALLAX_GPU).
backend='cpu': small, slow fallback good enough for tests (e.g. point-based init + few iterations)."""
import numpy as np
from parallax.types import CameraPose


def train_splats(images: dict[str, np.ndarray], poses: dict[str, CameraPose], points: np.ndarray,
                 colors: np.ndarray, out_ply: str, iters: int = 2000, backend: str = "auto",
                 max_gaussians: int = 300_000) -> str:
    """Train and write a standard 3DGS .ply (see parallax.splat_io). Return path."""
    raise NotImplementedError


def render_splats(ply_path: str, pose: CameraPose, backend: str = "auto") -> np.ndarray:
    """Render HxWx3 uint8 RGB of the splat scene from pose (same convention as types.CameraPose)."""
    raise NotImplementedError
