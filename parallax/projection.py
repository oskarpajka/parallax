"""Live projection of current webcam frames onto the 3D scene (projective texturing)."""
import numpy as np
from parallax.types import CameraPose


def project_points(points: np.ndarray, pose: CameraPose) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """points (N,3) world -> (uv (N,2) pixels, depth (N,), visible (N,) bool: in front and inside image)."""
    raise NotImplementedError


def colorize_points(points: np.ndarray, image: np.ndarray, pose: CameraPose,
                    depth_map: np.ndarray | None = None, depth_tol: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Sample image colors for points. If depth_map (HxW camera z) is given, points occluded by more than
    depth_tol (relative) get mask False. Return (colors (N,3) uint8, mask (N,) bool)."""
    raise NotImplementedError


def projector_uniforms(pose: CameraPose, near: float = 0.05, far: float = 1000.0) -> dict:
    """three.js/OpenGL projective-texture matrices for this webcam: {'viewMatrix': 16 floats column-major
    (world->GL camera, camera looks down -z, y up), 'projectionMatrix': 16 floats column-major matching K,
    width, height}. A world point mapped through P@V gives NDC whose ((x+1)/2*W, (1-y)/2*H) equals the
    OpenCV pixel of project_points."""
    raise NotImplementedError


def blend_weights(points: np.ndarray, normals: np.ndarray | None, poses: list[CameraPose]) -> np.ndarray:
    """(N, len(poses)) non-negative weights summing to 1 where any camera sees the point (else 0), favouring
    close, head-on views."""
    raise NotImplementedError
