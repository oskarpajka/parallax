"""Synthetic ground-truth scene: textured floor (y=0) + two walls (x=-3, z=-3), ray-cast in numpy."""
import numpy as np
from parallax.types import CameraPose

_rng = np.random.default_rng(7)


def _texture(seed, n=256):
    r = np.random.default_rng(seed)
    t = np.zeros((n, n, 3))
    for s in (4, 8, 16, 32, 64, 128):
        t += np.kron(r.random((s, s, 3)), np.ones((n // s, n // s, 1))) * (64 / s ** 0.5)
    t = (t - t.min()) / (t.max() - t.min())
    return (t * 255).astype(np.uint8)


TEX = [_texture(i) for i in range(3)]


def look_at(C, target, K, w, h, cam_id):
    C, target = np.asarray(C, float), np.asarray(target, float)
    f = target - C; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return CameraPose(cam_id, K, R, -R @ C, w, h)


def cameras(n=4, w=320, h=240, fov_deg=60):
    fx = w / 2 / np.tan(np.radians(fov_deg) / 2)
    K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]])
    out = []
    for i, a in enumerate(np.linspace(np.radians(15), np.radians(75), n)):
        C = [-1.0 + 5.5 * np.cos(a), 1.6 + 0.2 * i, -1.0 + 5.5 * np.sin(a)]
        out.append(look_at(C, [-1.2, 0.8, -1.2], K, w, h, f"cam{i}"))
    return out


def render(pose, depth=False):
    h, w = pose.height, pose.width
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
    d = (pose.R.T @ (np.linalg.inv(pose.K) @ pix.T)).T
    C = pose.center
    best = np.full(len(d), np.inf); col = np.full((len(d), 3), 140, np.uint8)
    planes = [(1, 0.0, (0, 2), 0), (0, -3.0, (2, 1), 1), (2, -3.0, (0, 1), 2)]  # axis, value, uv axes, tex
    for ax, val, (a1, a2), ti in planes:
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = (val - C[ax]) / d[:, ax]
        P = C + tt[:, None] * d
        ok = (tt > 0) & (tt < best) & (P[:, a1] >= -3) & (P[:, a1] <= 3) & (P[:, a2] >= -3) & (P[:, a2] <= 3)
        if ax != 1:
            ok &= (P[:, 1] >= 0) & (P[:, 1] <= 3)
        n = TEX[ti].shape[0]
        iu = np.clip(((P[:, a1] + 3) / 6 * n).astype(int), 0, n - 1)
        iv = np.clip(((P[:, a2] + 3) / 6 * n).astype(int), 0, n - 1)
        col[ok] = TEX[ti][iv[ok], iu[ok]]
        best[ok] = tt[ok]
    img = col.reshape(h, w, 3)
    if depth:
        z = (pose.R @ (C + best[:, None] * d).T).T[:, 2] if np.isfinite(best).any() else best
        return img, np.where(np.isfinite(best), z, np.inf).reshape(h, w)
    return img


def scene_points(n=20000, seed=0):
    r = np.random.default_rng(seed)
    a = r.uniform(-3, 3, (n, 2))
    k = r.integers(0, 3, n)
    P = np.zeros((n, 3))
    P[k == 0] = np.c_[a[k == 0, 0], np.zeros((k == 0).sum()), a[k == 0, 1]]
    P[k == 1] = np.c_[np.full((k == 1).sum(), -3.0), (a[k == 1, 1] + 3) / 2, a[k == 1, 0]]
    P[k == 2] = np.c_[a[k == 2, 0], (a[k == 2, 1] + 3) / 2, np.full((k == 2).sum(), -3.0)]
    return P


def with_movers(img, rng, k=3, frac=0.2):
    """Add k random solid rectangles (cars/people stand-ins) each covering ~frac/k of the image."""
    out = img.copy(); h, w = img.shape[:2]
    for _ in range(k):
        bw, bh = int(w * np.sqrt(frac / k)), int(h * np.sqrt(frac / k))
        x, y = rng.integers(0, w - bw), rng.integers(0, h - bh)
        out[y:y + bh, x:x + bw] = rng.integers(0, 255, 3)
    return out
