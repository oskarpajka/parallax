"""CPU (pure numpy) Gaussian-splat rasterizer and trainer.

Standard 3DGS math, no compiled extensions:
- screen-space 2D covariance via EWA of the 3D covariance (J R Sigma R^T J^T + low-pass),
- alpha compositing, sorted by depth per pixel, vectorised with padded per-pixel slots.

The trainer keeps splat centres at the input points and optimises color, opacity and
anisotropic scale with analytic gradients of the composited image (L1 loss).
"""
from __future__ import annotations

import numpy as np

PIX_EPS = 0.3            # low-pass added to the 2D covariance diagonal (px^2), as in 3DGS
NEAR = 0.05              # min camera-space z (world units) for a splat to be drawn
MAX_SLOTS = 48           # max splats composited per pixel (behind ~opaque front)
MAX_PAIRS = 12_000_000   # memory guard: (splat, pixel) pairs per view
F = np.float32


# ---------------------------------------------------------------- geometry

def quat_to_R(rots: np.ndarray) -> np.ndarray:
    """(N,4) wxyz unit quaternions -> (N,3,3) rotation matrices."""
    q = np.asarray(rots, np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - w * z); R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y); R[:, 2, 1] = 2 * (y * z + w * x); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R.astype(F)


def _project(pose, xyz):
    """world (N,3) -> pixel centre (u, v), camera z, 2x3 projection Jacobian (N,2,3)."""
    K = np.asarray(pose.K, np.float64)
    Xc = xyz @ np.asarray(pose.R, np.float64).T + np.asarray(pose.t, np.float64)
    x, y, z = Xc.T
    z = np.maximum(z, 1e-9)
    fx, fy, sk = K[0, 0], K[1, 1], K[0, 1]
    u = (fx * x + sk * y) / z + K[0, 2]
    v = fy * y / z + K[1, 2]
    J = np.empty((len(xyz), 2, 3), F)
    J[:, 0, 0] = fx / z; J[:, 0, 1] = sk / z; J[:, 0, 2] = -(fx * x + sk * y) / (z * z)
    J[:, 1, 0] = 0.0;   J[:, 1, 1] = fy / z; J[:, 1, 2] = -fy * y / (z * z)
    return u.astype(F), v.astype(F), Xc[:, 2].astype(F), J


def _cov2d(pose, xyz, scales, rots):
    """Per-splat pixel centre (u,v), camera z, M = J @ R (N,2,3), and 2x2 cov (a, b, c)."""
    u, v, zc, J = _project(pose, xyz)
    M = np.einsum("nij,jk->nik", J, np.asarray(pose.R, F))                # (N,2,3)
    Rq = quat_to_R(rots)                                                  # (N,3,3)
    s2 = np.asarray(scales, F) ** 2
    Sw = np.einsum("nij,nj,nkj->nik", Rq, s2, Rq)                         # R diag(s^2) R^T
    S2 = np.einsum("nij,njk,nlk->nil", M, Sw, M)                          # (N,2,2)
    a = S2[:, 0, 0] + PIX_EPS
    b = S2[:, 0, 1]
    c = S2[:, 1, 1] + PIX_EPS
    return u, v, zc, M, a, b, c


# ---------------------------------------------------------------- rasterizer

def rasterize(xyz, rgb, opacity, scales, rots, pose, bg=(0.0, 0.0, 0.0),
              cut=2.5, alpha_min=0.004, aux=None, sh=None):
    """Render one view. rgb (N,3) in [0,1], opacity (N,) in [0,1], scales (N,3), rots (N,4).

    sh: optional (N, K, 3) INRIA SH coefficients (parallax.splat_sh). When given, the
    per-splat color is the degree-(K-1... rounded) SH eval at the world-space direction
    pose.center -> mean (unclamped, as in INRIA) and `rgb` is ignored.

    Returns ((H, W, 3) float in [0,1] composite over `bg`, final transmittance (P,)).
    If `aux` is a dict it is filled with the intermediates needed by `backward()`.
    """
    xyz = np.asarray(xyz, np.float64)
    N = len(xyz)
    h, w = int(pose.height), int(pose.width)
    bg = np.asarray(bg, F)
    from_sh = sh is not None
    if from_sh:
        from parallax.splat_sh import eval_sh_color
        sh = np.asarray(sh, np.float32)
        dirs = (xyz - np.asarray(pose.center, np.float64)).astype(F)
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
        rgb = eval_sh_color(round(sh.shape[1] ** 0.5) - 1, sh, dirs)
        rgb = np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0)
    rgb = np.asarray(rgb, F)
    if N == 0:
        if aux is not None:
            _fill_empty_aux(aux, N, h, w, rgb, opacity, scales, bg)
        return np.tile(bg, (h, w, 1)), np.ones(h * w, F)

    u, v, zc, M, a, b, c = _cov2d(pose, xyz, scales, rots)
    det = a * c - b * b
    ok = (zc > NEAR) & (det > 1e-12) & (u > -w) & (u < 2 * w) & (v > -h) & (v < 2 * h)
    lam = 0.5 * ((a + c) + np.sqrt(np.maximum((a - c) ** 2 + 4 * b * b, 0.0)))
    rad = np.ceil(cut * np.sqrt(lam)).astype(np.int64)
    np.clip(rad, 1, 64, out=rad)

    def boxes(rad):
        x0 = np.clip(np.floor(u) - rad, 0, w).astype(np.int64)
        x1 = np.clip(np.floor(u) + rad + 1, 0, w).astype(np.int64)
        y0 = np.clip(np.floor(v) - rad, 0, h).astype(np.int64)
        y1 = np.clip(np.floor(v) + rad + 1, 0, h).astype(np.int64)
        nx, ny = x1 - x0, y1 - y0
        cnt = nx * ny
        cnt[~ok] = 0
        return x0, y0, nx, ny, cnt

    x0, y0, nx, ny, cnt = boxes(rad)
    total = int(cnt.sum())
    while total > MAX_PAIRS and cut > 1.2:      # shrink the cut if memory would blow up
        cut -= 0.5
        rad = np.ceil(cut * np.sqrt(lam)).astype(np.int64)
        np.clip(rad, 1, 64, out=rad)
        x0, y0, nx, ny, cnt = boxes(rad)
        total = int(cnt.sum())

    if total == 0:
        if aux is not None:
            _fill_empty_aux(aux, N, h, w, rgb, opacity, scales, bg)
        return np.tile(bg, (h, w, 1)), np.ones(h * w, F)

    gi = np.repeat(np.arange(N), cnt)
    base = np.repeat(np.cumsum(cnt) - cnt, cnt)
    k = np.arange(total) - base
    px = x0[gi] + k % nx[gi]
    py = y0[gi] + k // nx[gi]
    du = (px - u[gi]).astype(F)
    dv = (py - v[gi]).astype(F)

    inv = F(1.0) / det[gi]
    q1 = (c[gi] * du - b[gi] * dv) * inv        # Sigma^-1 d
    q2 = (-b[gi] * du + a[gi] * dv) * inv
    power = du * q1 + dv * q2
    g_w = np.exp(-0.5 * power)
    alpha = np.asarray(opacity, F)[gi] * g_w
    alpha[~np.isfinite(alpha)] = 0.0
    keep = (alpha > alpha_min) & (power <= cut * cut)   # elliptical prune
    if not keep.all():
        gi, px, py, q1, q2, alpha, g_w = (m[keep] for m in (gi, px, py, q1, q2, alpha, g_w))
    pix = py * w + px
    depth = zc[gi]

    order = np.lexsort((depth, pix))
    pix, gi, alpha, g_w, q1, q2 = (m[order] for m in (pix, gi, alpha, g_w, q1, q2))
    Mp = len(pix)

    first = np.empty(Mp, bool)                    # slot index within each pixel run
    first[0] = True
    first[1:] = pix[1:] != pix[:-1]
    run_start = np.maximum.accumulate(np.where(first, np.arange(Mp), 0))
    slot = np.arange(Mp) - run_start
    keep = slot < MAX_SLOTS
    if not keep.all():
        pix, gi, alpha, g_w, q1, q2, slot = (m[keep] for m in (pix, gi, alpha, g_w, q1, q2, slot))
    np.clip(alpha, 0.0, 0.999, out=alpha)

    P, L = h * w, MAX_SLOTS
    flat = pix * L + slot
    a_pad = np.zeros(P * L, F)
    a_pad[flat] = alpha
    col = np.asarray(rgb, F)[gi]
    if not from_sh:                      # SH colors are unclamped, as in INRIA
        col = np.clip(col, 0.0, 1.0)
    c_pad = np.zeros((P * L, 3), F)
    c_pad[flat] = col

    one_m = (1.0 - a_pad).reshape(P, L)
    T_incl = np.cumprod(one_m, axis=1, dtype=F)    # transmittance after each slot
    T_bef = np.empty_like(T_incl)
    T_bef[:, 0] = 1.0
    T_bef[:, 1:] = T_incl[:, :-1]
    a_r = a_pad.reshape(P, L)
    c_r = c_pad.reshape(P, L, 3)
    C = ((a_r * T_bef)[:, :, None] * c_r).sum(axis=1, dtype=F)
    Tfin = T_incl[:, -1]
    img = (C + Tfin[:, None] * bg).reshape(h, w, 3)

    if aux is not None:
        gip = np.full(P * L, -1, np.int64)
        gip[flat] = gi
        aux.update(dict(P=P, L=L, a_r=a_r, T_bef=T_bef, c_r=c_r, T_final=Tfin,
                        gi_pad=gip.reshape(P, L), g_w=g_w, q1=q1, q2=q2, gi=gi, alpha=alpha,
                        pix=pix, flat=flat, M=M, bg=bg, rgb=np.asarray(rgb, F),
                        opacity=np.asarray(opacity, F),
                        scales=np.asarray(scales, F), N=N))
    return img, Tfin


def _fill_empty_aux(aux, N, h, w, rgb, opacity, scales, bg=(0, 0, 0)):
    P, L = h * w, MAX_SLOTS
    aux.update(dict(P=P, L=L, a_r=np.zeros((P, L), F), T_bef=np.ones((P, L), F),
                    c_r=np.zeros((P, L, 3), F), T_final=np.ones(P, F),
                    gi_pad=np.full((P, L), -1, np.int64), g_w=np.zeros(0, F), q1=np.zeros(0, F),
                    q2=np.zeros(0, F), gi=np.zeros(0, np.int64), alpha=np.zeros(0, F),
                    pix=np.zeros(0, np.int64), flat=np.zeros(0, np.int64),
                    M=np.zeros((N, 2, 3), F), bg=np.asarray(bg, F), rgb=np.asarray(rgb, F),
                    opacity=np.asarray(opacity, F), scales=np.asarray(scales, F), N=N))


def backward(aux: dict, dLdimg: np.ndarray):
    """Gradient of the loss w.r.t. per-splat color, opacity logit and log-scale.
    `dLdimg` is d loss / d image, float (h, w, 3). Returns dict of gradients."""
    P, L = aux["P"], aux["L"]
    G = dLdimg.reshape(P, 3).astype(F)
    a_r, T_bef, c_r, gi_pad = aux["a_r"], aux["T_bef"], aux["c_r"], aux["gi_pad"]

    B = (a_r * T_bef)[:, :, None] * c_r                    # per-slot contribution
    S = np.cumsum(B[:, ::-1], axis=1)[:, ::-1]             # S_l = sum_{m >= l} B_m
    S_after = np.zeros_like(S)
    S_after[:, :-1] = S[:, 1:]
    S_after += aux["T_final"][:, None, None] * aux["bg"]   # composite continues into the background

    # d loss / d alpha per slot: G . (T_l c_l - S_{l+1} / (1 - alpha_l))
    dA = ((T_bef[:, :, None] * c_r
           - S_after / np.maximum(1.0 - a_r, F(1e-4))[:, :, None]) * G[:, None, :]).sum(axis=2)

    N = aux["N"]
    mask = gi_pad >= 0
    if not mask.any():
        z = np.zeros
        return dict(dcol=z((N, 3)), dlogit_o=z(N), dlog_s=z((N, 3)))
    gi_flat = gi_pad[mask]

    dcol_pair = (a_r * T_bef)[:, :, None] * G[:, None, :]
    dcol = np.stack([np.bincount(gi_flat, weights=dcol_pair[..., ch][mask], minlength=N)
                     for ch in range(3)], axis=1)

    dpair = dA[mask] * (-0.5 * aux["alpha"])               # d loss / d power per kept pair
    g_w = aux["g_w"]
    o = np.clip(aux["opacity"], 1e-4, 1 - 1e-4)
    do_pair = dA[mask] * g_w * o[gi_flat] * (1 - o[gi_flat])
    dlogit_o = np.bincount(gi_flat, weights=do_pair, minlength=N)

    q1, q2 = aux["q1"], aux["q2"]
    s = np.clip(aux["scales"], 1e-6, None)
    dlog_s = np.zeros((N, 3))
    for k in range(3):                                     # d power / d log s_k
        m1, m2 = aux["M"][:, 0, k], aux["M"][:, 1, k]
        mkQ = m1[gi_flat] * q1 + m2[gi_flat] * q2
        w = dpair * (-2.0 * s[gi_flat, k] ** 2 * mkQ ** 2)
        dlog_s[:, k] = np.bincount(gi_flat, weights=w, minlength=N)
    return dict(dcol=dcol, dlogit_o=dlogit_o, dlog_s=dlog_s)


# ---------------------------------------------------------------- trainer

class _Adam:
    def __init__(self, lrs):
        self.m = []
        self.v = []
        self.lrs = list(lrs)
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        b1, b2 = 0.9, 0.999
        if len(self.m) != len(params):
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        out = []
        for p, g, m, v, lr in zip(params, grads, self.m, self.v, self.lrs):
            g = np.nan_to_num(g)
            m *= b1; m += (1 - b1) * g
            v *= b2; v += (1 - b2) * g * g
            mh = m / (1 - b1 ** self.t)
            vh = v / (1 - b2 ** self.t)
            out.append(p - lr * mh / (np.sqrt(vh) + 1e-8))
        return out


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _nn_scale(xyz, k=3):
    """Median distance to the k-th nearest neighbour (coverage-aware splat radius)."""
    from scipy.spatial import cKDTree
    n = len(xyz)
    tree = cKDTree(xyz)
    d, _ = tree.query(xyz, k=min(k + 1, n))
    dnn = d if d.ndim == 1 else np.median(d[:, 1:], axis=1)
    return np.maximum(dnn, 1e-3)


def train(images: dict, poses: dict, points: np.ndarray, colors: np.ndarray,
          iters: int = 2000, max_gaussians: int = 300_000, verbose=False):
    """Fit splats on the CPU. Returns dict(xyz, rgb, opacity, scales, rots, bg, psnr).

    Splats start at the input points (subsampled to max_gaussians); the trainer
    optimises color, opacity and anisotropic scale (points stay where they are),
    estimates the background colour from weakly-covered pixels, and keeps the
    checkpoint with the best mean training PSNR.
    """
    ids = [i for i in images if i in poses]
    if not ids:
        raise ValueError("train: no camera with both an image and a pose")
    targets = {i: np.asarray(images[i], np.float32) / 255.0 for i in ids}

    xyz = np.asarray(points, np.float64).copy()
    col = np.asarray(colors, np.float32).copy()
    if col.dtype == np.uint8 or (col.size and col.max() > 1.5):
        col = col / 255.0
    col = np.clip(col, 0.0, 1.0)
    if len(xyz) > max_gaussians:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(xyz), max_gaussians, replace=False)
        xyz, col = xyz[idx], col[idx]

    N = len(xyz)
    s_init = _nn_scale(xyz)
    log_s = np.repeat(np.log(np.clip(s_init, 1e-3, None))[:, None], 3, axis=1).astype(np.float32)
    logit_o = np.full(N, np.log(9.0), np.float32)        # opacity ~ 0.9
    rots = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (N, 1))

    ext = xyz.max(0) - xyz.min(0) if N else np.zeros(3)
    s_max = 0.05 * float(np.linalg.norm(ext)) + 1e-3
    bg = np.array([0.5, 0.5, 0.5], F)

    opt = _Adam([0.04, 0.03, 0.03])
    best = dict(psnr=-1e9, col=col.copy(), logit_o=logit_o.copy(), log_s=log_s.copy(), bg=bg.copy())
    eval_every = max(10, iters // 6)
    nviews = len(ids)

    def params():
        return xyz, col, _sigmoid(logit_o), np.exp(log_s), rots

    def evaluate():
        """One render per view; refreshes the background from weakly-covered pixels
        and returns the mean training PSNR (rendered with the refreshed background)."""
        nonlocal bg
        samples, renders = [], {}
        for i in ids:
            r, Tfin = rasterize(*params(), poses[i], bg)
            renders[i] = (r, Tfin)
            Tm = Tfin.reshape(int(poses[i].height), int(poses[i].width))
            m = Tm > 0.5
            if m.any():
                samples.append(targets[i][m])
        bg_old = bg
        if samples:
            cand = np.median(np.concatenate(samples), axis=0)
            if np.isfinite(cand).all():
                bg = cand.astype(F)
        ps = 0.0
        for i in ids:
            r, Tfin = renders[i]
            hh, ww = int(poses[i].height), int(poses[i].width)
            r = r + Tfin.reshape(hh, ww, 1) * (bg - bg_old)
            ps += 10 * np.log10(1.0 / max(float(np.mean((r - targets[i]) ** 2)), 1e-9))
        return ps / len(ids)

    for it in range(max(1, iters)):
        frac = it / max(1, iters - 1)
        warm = 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * frac))
        opt.lrs = [0.04 * warm, 0.03 * warm, 0.03 * warm]

        vid = ids[it % nviews]
        aux = {}
        img, _ = rasterize(*params(), poses[vid], bg, aux=aux)
        tgt = targets[vid]
        dL = np.sign(img - tgt) / (aux["P"] * 3.0)
        grads = backward(aux, dL)
        col, logit_o, log_s = opt.step([col, logit_o, log_s],
                                       [grads["dcol"], grads["dlogit_o"], grads["dlog_s"]])
        np.clip(col, 0.0, 1.0, out=col)
        np.clip(logit_o, -8.0, 8.0, out=logit_o)
        np.clip(log_s, np.log(1e-4), np.log(s_max), out=log_s)

        if (it + 1) % eval_every == 0 or it == iters - 1:
            ps = evaluate()
            if ps > best["psnr"]:
                best = dict(psnr=ps, col=col.copy(), logit_o=logit_o.copy(),
                            log_s=log_s.copy(), bg=bg.copy())
            if verbose:
                print(f"[splat_np] iter {it + 1}/{iters} train psnr {ps:.2f} bg {bg.round(2)}")

    return dict(xyz=xyz, rgb=np.clip(best["col"], 0, 1), opacity=_sigmoid(best["logit_o"]),
                scales=np.exp(best["log_s"]), rots=rots, bg=best["bg"], psnr=best["psnr"])
