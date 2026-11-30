"""Camera pose estimation from static backgrounds.
backend='modal': VGGT or MASt3R on a Modal GPU (GPU type from env PARALLAX_GPU, default T4).
backend='cpu': COLMAP/pycolmap or OpenCV SfM fallback. backend='auto': modal if available else cpu."""
import numpy as np
from parallax.types import PoseResult


def estimate_poses(images: dict[str, np.ndarray], backend: str = "auto") -> PoseResult:
    """images: cam_id -> HxWx3 uint8 RGB static background (one per camera, different viewpoints, possibly
    different resolutions). Return poses for every camera it could register (at least 2), with K estimated,
    plus world points/colors. Gauge (similarity) free."""
    raise NotImplementedError
