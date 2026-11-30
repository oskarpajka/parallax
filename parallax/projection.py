"""Live projection of current webcam frames onto the 3D scene (projective texturing)."""
from __future__ import annotations

import numpy as np

from parallax.types import CameraPose

_EPS = 1e-12


def project_points(points: np.ndarray, pose: CameraPose) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """points (N,3) world -> (uv (N,2) pixels, depth (N,) camera z, visible (N,) bool: in front and inside image)."""
    pts = np.asarray(points, float).reshape(-1, 3)
    Xc = pts @ np.asarray(pose.R, float).T + np.asarray(pose.t, float)
    z = Xc[:, 2]
    zsafe = np.where(z > _EPS, z, 1.0)
    uv = (Xc[:, :2] / zsafe[:, None]) @ np.asarray(pose.K, float)[:2, :2].T + np.asarray(pose.K, float)[:2, 2]
    visible = ((z > _EPS)
               & (uv[:, 0] >= 0) & (uv[:, 0] < pose.width)
               & (uv[:, 1] >= 0) & (uv[:, 1] < pose.height))
    return uv, z, visible


def colorize_points(points: np.ndarray, image: np.ndarray, pose: CameraPose,
                    depth_map: np.ndarray | None = None, depth_tol: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Sample image colors for points. If depth_map (HxW camera z) is given, points occluded by more than
    depth_tol (relative) get mask False. Return (colors (N,3) uint8, mask (N,) bool)."""
    pts = np.asarray(points, float).reshape(-1, 3)
    img = np.asarray(image)
    if img.ndim != 3 or img.shape[-1] != 3:
        raise ValueError(f"expected an HxWx3 RGB image, got shape {img.shape}")
    uv, z, visible = project_points(pts, pose)
    u = np.clip(np.floor(uv[:, 0]).astype(np.int64), 0, pose.width - 1)
    v = np.clip(np.floor(uv[:, 1]).astype(np.int64), 0, pose.height - 1)
    colors = img[v, u]
    mask = visible
    if depth_map is not None:
        dm = np.asarray(depth_map, float)
        if dm.shape != img.shape[:2]:
            raise ValueError(f"depth_map shape {dm.shape} does not match image {img.shape[:2]}")
        # depth maps in this project (tests/synth.render(depth=True)) store (R @ X)[2],
        # i.e. camera z without the translation; add t[2] back to get the camera-space
        # depth that project_points returns
        d = dm[v, u] + float(np.asarray(pose.t, float)[2])
        # a point is occluded when the visible surface in front of it is closer by
        # more than depth_tol (relative); missing depth (inf) never occludes
        occluded = np.isfinite(d) & (z > d * (1.0 + depth_tol) + _EPS)
        mask = visible & ~occluded
    return colors.astype(np.uint8), mask


def projector_uniforms(pose: CameraPose, near: float = 0.05, far: float = 1000.0) -> dict:
    """three.js/OpenGL projective-texture matrices for this webcam: {'viewMatrix': 16 floats column-major
    (world->GL camera, camera looks down -z, y up), 'projectionMatrix': 16 floats column-major matching K,
    width, height}. A world point mapped through P@V gives NDC whose ((x+1)/2*W, (1-y)/2*H) equals the
    OpenCV pixel of project_points."""
    K = np.asarray(pose.K, float)
    R = np.asarray(pose.R, float)
    t = np.asarray(pose.t, float)
    fx, fy = K[0, 0], K[1, 1]
    if not (fx > 0 and fy > 0):
        raise ValueError("camera matrix needs positive focal lengths")

    # world -> OpenCV camera, then flip to GL (y up, camera looks down -z)
    flip = np.diag([1.0, -1.0, -1.0])
    R_gl = flip @ R
    t_gl = flip @ t
    V = np.eye(4)
    V[:3, :3] = R_gl
    V[:3, 3] = t_gl

    # symmetric frustum matching K: r - l = near * W / fx, t - b = near * H / fy
    n, f = float(near), float(far)
    if not (0.0 < n < f):
        raise ValueError("need 0 < near < far")
    P = np.zeros((4, 4))
    P[0, 0] = 2.0 * n / (n * pose.width / fx)      # = 2 * fx / W
    P[1, 1] = 2.0 * n / (n * pose.height / fy)     # = 2 * fy / H
    P[0, 2] = 0.0
    P[1, 2] = 0.0
    P[2, 2] = -(f + n) / (f - n)
    P[2, 3] = -2.0 * f * n / (f - n)
    P[3, 2] = -1.0

    return {
        "viewMatrix": [float(x) for x in V.flatten(order="F")],
        "projectionMatrix": [float(x) for x in P.flatten(order="F")],
        "width": int(pose.width),
        "height": int(pose.height),
    }


def blend_weights(points: np.ndarray, normals: np.ndarray | None, poses: list[CameraPose]) -> np.ndarray:
    """(N, len(poses)) non-negative weights summing to 1 where any camera sees the point (else 0), favouring
    close, head-on views."""
    pts = np.asarray(points, float).reshape(-1, 3)
    if normals is not None:
        nrm = np.asarray(normals, float).reshape(-1, 3)
        norm = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.divide(nrm, norm, out=np.zeros_like(nrm), where=norm > _EPS)
    scores = np.zeros((len(pts), len(poses)))
    for i, pose in enumerate(poses):
        _, z, vis = project_points(pts, pose)
        to_cam = pose.center[None, :] - pts
        dist = np.linalg.norm(to_cam, axis=1)
        dist = np.where(dist > _EPS, dist, 1.0)
        facing = np.ones(len(pts))
        if normals is not None:
            facing = np.clip(np.sum(nrm * (to_cam / dist[:, None]), axis=1), 0.0, 1.0)
        scores[:, i] = np.where(vis, facing / (dist * dist), 0.0)
    total = scores.sum(axis=1, keepdims=True)
    w = np.divide(scores, total, out=np.zeros_like(scores), where=total > _EPS)
    return w
