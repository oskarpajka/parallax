"""GPU/local Gaussian-splat rasterizer and trainer (pure torch, autograd).

Same rasterizer semantics as parallax.splat_np (EWA screen covariance, depth-sorted
alpha compositing over padded per-pixel slots) but built as a torch graph so gradients
come from autograd. The trainer is a standard 3DGS loop: Adam on position, color,
opacity, scale and rotation, gradient-based densification (split/duplicate), opacity
pruning and reset. Device: CUDA if available, then Apple MPS, then CPU.
"""
from __future__ import annotations

import time

import numpy as np
import torch

PIX_EPS = 0.3
NEAR = 0.05
MAX_SLOTS = 48
MAX_PAIRS = 40_000_000


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- rasterizer

def quat_to_R(q: torch.Tensor) -> torch.Tensor:
    """(N,4) quaternions (wxyz, any scale) -> (N,3,3) rotation matrices."""
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(1)
    r00 = 1 - 2 * (y * y + z * z); r01 = 2 * (x * y - w * z); r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z); r11 = 1 - 2 * (x * x + z * z); r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y); r21 = 2 * (y * z + w * x); r22 = 1 - 2 * (x * x + y * y)
    return torch.stack([r00, r01, r02, r10, r11, r12, r20, r21, r22], dim=1).reshape(-1, 3, 3)


def _pair_indices(u, v, zc, a, b, c, w, h, cut):
    """no_grad: (splat, pixel) pairs to composite. Returns (pix, gi, slot) or None."""
    N = u.shape[0]
    det = a * c - b * b
    ok = (zc > NEAR) & (det > 1e-12) & (u > -w) & (u < 2 * w) & (v > -h) & (v < 2 * h)
    lam = 0.5 * ((a + c) + ((a - c) ** 2 + 4 * b * b).sqrt())
    uf, vf = u.floor(), v.floor()
    rad = (cut * lam.sqrt()).ceil().clamp(1, 64).long()

    def boxes(rad):
        x0 = (uf.long() - rad).clamp(0, w)
        x1 = (uf.long() + rad + 1).clamp(0, w)
        y0 = (vf.long() - rad).clamp(0, h)
        y1 = (vf.long() + rad + 1).clamp(0, h)
        nx, ny = x1 - x0, y1 - y0
        cnt = (nx * ny).masked_fill(~ok, 0)
        return x0, y0, nx, ny, cnt

    x0, y0, nx, ny, cnt = boxes(rad)
    total = int(cnt.sum())
    while total > MAX_PAIRS and cut > 1.2:
        cut -= 0.5
        rad = (cut * lam.sqrt()).ceil().clamp(1, 64).long()
        x0, y0, nx, ny, cnt = boxes(rad)
        total = int(cnt.sum())
    if total == 0:
        return None

    gi = torch.repeat_interleave(torch.arange(N, device=u.device), cnt)
    base = torch.repeat_interleave(cnt.cumsum(0) - cnt, cnt)
    k = torch.arange(total, device=u.device) - base
    pix = (y0[gi] + k // nx[gi]) * w + x0[gi] + k % nx[gi]
    depth = zc[gi]
    dmin, dmax = depth.min(), depth.max()
    span = (dmax - dmin).clamp_min(1e-9)
    di = ((depth - dmin) / span * ((1 << 20) - 1)).long()
    order = torch.argsort(pix * (1 << 21) + di)          # sort by (pixel, depth)
    pix, gi = pix[order], gi[order]

    first = pix.new_zeros(len(pix), dtype=torch.bool)
    first[0] = True
    first[1:] = pix[1:] != pix[:-1]
    run_start = torch.where(first, torch.arange(len(pix), device=pix.device),
                            pix.new_zeros(len(pix))).cummax(0).values
    slot = torch.arange(len(pix), device=pix.device) - run_start
    keep = slot < MAX_SLOTS
    return pix[keep], gi[keep], slot[keep]


def rasterize(xyz, rgb, opacity, log_s, quat, view, bg, cut=2.5, alpha_min=0.004,
              clamp_rgb=True):
    """Differentiable render of one view. Returns (img (h,w,3), T_final (P,))."""
    K, R, t = view["K"], view["R"], view["t"]
    h, w = int(view["h"]), int(view["w"])
    P = h * w
    if xyz.shape[0] == 0:
        return bg.expand(h, w, 3).clone(), torch.ones(P, device=xyz.device)

    Xc = xyz @ R.T + t
    x, y, zc = Xc.unbind(1)
    z = zc.clamp_min(1e-9)
    fx, fy, sk = K[0, 0], K[1, 1], K[0, 1]
    u = (fx * x + sk * y) / z + K[0, 2]
    v = fy * y / z + K[1, 2]

    J = torch.zeros(len(xyz), 2, 3, device=xyz.device, dtype=xyz.dtype)
    J[:, 0, 0] = fx / z; J[:, 0, 1] = sk / z; J[:, 0, 2] = -(fx * x + sk * y) / (z * z)
    J[:, 1, 1] = fy / z; J[:, 1, 2] = -fy * y / (z * z)
    M = J @ R                                            # (N,2,3)
    Rq = quat_to_R(quat)
    s2 = log_s.exp() ** 2
    Sw = (Rq * s2.unsqueeze(1)) @ Rq.transpose(1, 2)      # R diag(s^2) R^T
    S2 = M @ Sw @ M.transpose(1, 2)                      # (N,2,2)
    a = S2[:, 0, 0] + PIX_EPS
    b = S2[:, 0, 1]
    cc = S2[:, 1, 1] + PIX_EPS

    with torch.no_grad():
        idx = _pair_indices(u.detach(), v.detach(), zc.detach(), a.detach(), b.detach(),
                            cc.detach(), w, h, cut)
    if idx is None:
        return bg.expand(h, w, 3).clone(), torch.ones(P, device=xyz.device)
    pix, gi, slot = idx
    if len(pix) == 0:
        return bg.expand(h, w, 3).clone(), torch.ones(P, device=xyz.device)

    du = (pix % w).to(xyz.dtype) - u[gi]
    dv = torch.div(pix, w, rounding_mode="floor").to(xyz.dtype) - v[gi]
    det = (a * cc - b * b).clamp_min(1e-12)[gi]
    q1 = (cc[gi] * du - b[gi] * dv) / det
    q2 = (-b[gi] * du + a[gi] * dv) / det
    power = du * q1 + dv * q2
    alpha = (opacity[gi] * torch.exp(-0.5 * power)).clamp(0.0, 0.999)
    with torch.no_grad():
        keep = alpha.detach() > alpha_min
        if not bool(keep.all()):
            pix, gi, slot, alpha = pix[keep], gi[keep], slot[keep], alpha[keep]

    L = MAX_SLOTS
    flat = pix * L + slot
    a_pad = torch.zeros(P * L, device=xyz.device, dtype=xyz.dtype).index_put((flat,), alpha)
    col = rgb[gi]
    if clamp_rgb:                        # SH colors are unclamped, as in INRIA
        col = col.clamp(0.0, 1.0)
    c_pad = torch.zeros(P * L, 3, device=xyz.device, dtype=xyz.dtype).index_put(
        (flat,), col).reshape(P, L, 3)

    a_r = a_pad.reshape(P, L)
    T_incl = torch.cumprod(1.0 - a_r, dim=1)
    T_bef = torch.cat([torch.ones(P, 1, device=xyz.device, dtype=xyz.dtype), T_incl[:, :-1]], dim=1)
    Tfin = T_incl[:, -1]
    C = ((a_r * T_bef).unsqueeze(-1) * c_pad).sum(dim=1)
    img = (C + Tfin.unsqueeze(-1) * bg).reshape(h, w, 3)
    return img, Tfin


# ---------------------------------------------------------------- trainer

class _Adam:
    """Adam over a fixed list of leaf tensors; per-parameter state grows with them."""

    def __init__(self, lrs, betas=(0.9, 0.999)):
        self.lrs = list(lrs)
        self.b1, self.b2 = betas
        self.t = 0
        self.m = None
        self.v = None

    @torch.no_grad()
    def _sync_state(self, params):
        if self.m is None or len(self.m) != len(params):
            self.m = [torch.zeros_like(p) for p in params]
            self.v = [torch.zeros_like(p) for p in params]
        for i, (m, p) in enumerate(zip(self.m, params)):
            if m.shape[0] < p.shape[0]:                    # grew (densification)
                n = p.shape[0] - m.shape[0]
                self.m[i] = torch.cat([m, torch.zeros(n, *p.shape[1:], device=p.device)])
                self.v[i] = torch.cat([self.v[i], torch.zeros(n, *p.shape[1:], device=p.device)])

    @torch.no_grad()
    def step(self, params, grads):
        self._sync_state(params)
        self.t += 1
        out = []
        for i, (p, g, m, v, lr) in enumerate(zip(params, grads, self.m, self.v, self.lrs)):
            if not torch.is_tensor(g):
                g = torch.zeros_like(p)
            g = torch.nan_to_num(g)
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            mh = m / (1 - self.b1 ** self.t)
            vh = v / (1 - self.b2 ** self.t)
            out.append(p - lr * mh / (vh.sqrt() + 1e-8))
        return out


def _nn_scale(xyz_np: np.ndarray, k=3) -> np.ndarray:
    """Median distance to the k-th nearest neighbour (CPU, once at init)."""
    from scipy.spatial import cKDTree
    if len(xyz_np) <= k:
        return np.full(len(xyz_np), 1e-3)
    tree = cKDTree(xyz_np)
    d, _ = tree.query(xyz_np, k=k + 1)
    return np.maximum(np.median(d[:, 1:], axis=1), 1e-3)


def _views(images, poses, device):
    out = []
    for i in images:
        if i not in poses:
            continue
        p = poses[i]
        out.append(dict(
            id=i,
            K=torch.as_tensor(np.asarray(p.K, np.float32), device=device),
            R=torch.as_tensor(np.asarray(p.R, np.float32), device=device),
            t=torch.as_tensor(np.asarray(p.t, np.float32), device=device),
            target=torch.as_tensor(np.asarray(images[i], np.float32) / 255.0, device=device),
            h=int(p.height), w=int(p.width)))
    if not out:
        raise ValueError("train: no camera with both an image and a pose")
    return out


@torch.no_grad()
def _screen_sigma(xyz, log_s, quat, view):
    """Projected gaussian radius in pixels (for the split-vs-duplicate rule)."""
    Xc = xyz @ view["R"].T + view["t"]
    z = Xc[:, 2].clamp_min(1e-9)
    fx, fy = view["K"][0, 0], view["K"][1, 1]
    Rq = quat_to_R(quat)
    s2 = log_s.exp() ** 2
    sig = ((Rq * s2.unsqueeze(1)) @ Rq.transpose(1, 2)).diagonal(dim1=1, dim2=2).sqrt()
    return (sig.max(dim=1).values * fx / z + 1.0)  # ~pixels, upper bound


def train(images: dict, poses: dict, points: np.ndarray, colors: np.ndarray,
          iters: int = 2000, max_gaussians: int = 300_000, device=None,
          time_budget_s: float | None = None, verbose=False):
    """3DGS training. Returns dict(xyz, rgb, opacity, scales, rots, bg, psnr)."""
    device = device or pick_device()
    views = _views(images, poses, device)
    t_start = time.time()

    xyz_np = np.asarray(points, np.float32).copy()
    col_np = np.asarray(colors, np.float32).copy()
    if col_np.dtype == np.uint8 or (col_np.size and col_np.max() > 1.5):
        col_np = (col_np / 255.0).astype(np.float32)
    col_np = np.clip(col_np, 0, 1)
    if len(xyz_np) > max_gaussians:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(xyz_np), max_gaussians, replace=False)
        xyz_np, col_np = xyz_np[idx], col_np[idx]

    s_init = np.asarray(_nn_scale(xyz_np), np.float32)
    N0 = len(xyz_np)
    xyz = torch.tensor(xyz_np, device=device)
    rgb = torch.tensor(col_np, device=device)
    logit_o = torch.full((N0,), float(np.log(9.0)), device=device)
    log_s = torch.tensor(np.log(np.clip(s_init, 1e-3, None))[:, None].repeat(3, 1), device=device)
    quat = torch.tensor(np.tile([1.0, 0.0, 0.0, 0.0], (N0, 1)), device=device, dtype=torch.float32)
    ext = xyz_np.max(0) - xyz_np.min(0) if N0 else np.zeros(3)
    s_max = 0.05 * float(np.linalg.norm(ext)) + 1e-3
    bg = torch.full((3,), 0.5, device=device)

    lrs = [1.6e-4, 2.5e-3, 5e-2, 5e-3, 1e-3]           # xyz, rgb, opacity, scale, rot
    opt = _Adam(lrs)

    grad_acc = torch.zeros(N0, device=device)
    grad_cnt = 0
    best = dict(psnr=-1e9, state=None)
    eval_every = max(50, iters // 8)
    dens_from = max(100, iters // 8)
    dens_until = max(300, int(iters * 0.85))
    dens_every = 100

    def params():
        return [xyz, rgb, logit_o, log_s, quat]

    def snapshot():
        return dict(xyz=xyz.cpu().numpy(), rgb=rgb.clamp(0, 1).cpu().numpy(),
                    opacity=torch.sigmoid(logit_o).cpu().numpy(),
                    scales=log_s.exp().cpu().numpy(), rots=quat.cpu().numpy(),
                    bg=bg.cpu().numpy())

    @torch.no_grad()
    def evaluate():
        nonlocal bg
        samples = []
        for view in views:
            _, Tfin = rasterize(xyz, rgb, torch.sigmoid(logit_o), log_s.exp(), quat, view, bg)
            m = Tfin.reshape(view["h"], view["w"]) > 0.5
            if bool(m.any()):
                samples.append(view["target"][m])
        if samples:
            cand = torch.cat(samples).median(dim=0).values
            if torch.isfinite(cand).all():
                bg = cand
        ps = 0.0
        for view in views:
            img, _ = rasterize(xyz, rgb, torch.sigmoid(logit_o), log_s.exp(), quat, view, bg)
            ps += float(10 * torch.log10(1.0 / ((img - view["target"]) ** 2).mean().clamp_min(1e-9)))
        return ps / len(views)

    for it in range(max(1, iters)):
        if time_budget_s is not None and time.time() - t_start > time_budget_s:
            if verbose:
                print(f"[splat_gpu] time budget reached at iter {it}")
            break
        view = views[it % len(views)]
        for p in (xyz, rgb, logit_o, log_s, quat):
            p.requires_grad_(True)
        img, _ = rasterize(xyz, rgb, torch.sigmoid(logit_o), log_s.exp(), quat, view, bg)
        loss = (img - view["target"]).abs().mean()
        if not loss.requires_grad:      # no gaussian visible in this view: nothing to learn
            continue
        plist = [xyz, rgb, logit_o, log_s, quat]
        grads = [g if g is not None else torch.zeros_like(p) for g, p in
                 zip(torch.autograd.grad(loss, plist, allow_unused=True), plist)]
        with torch.no_grad():
            grad_acc += grads[0].abs().sum(1)
            grad_cnt += 1
            new = opt.step(params(), grads)
            xyz, rgb = new[0], new[1].clamp(0, 1)
            logit_o, log_s, quat = new[2], new[3], new[4]
            log_s = log_s.clamp(np.log(1e-5), np.log(s_max))
            logit_o = logit_o.clamp(-8.0, 8.0)

        # ---- densification (split big-screen gaussians, duplicate small ones)
        if (dens_from <= it <= dens_until and (it - dens_from) % dens_every == 0
                and xyz.shape[0] < max_gaussians):
            with torch.no_grad():
                mean_grad = grad_acc / max(grad_cnt, 1)
                grad_acc.zero_()
                grad_cnt = 0
                thresh = torch.quantile(mean_grad, 0.75).clamp_min(1e-9)
                sel = mean_grad > thresh
                cap = int(xyz.shape[0] * 0.3)
                if int(sel.sum()) > cap:
                    idx = mean_grad.argsort(descending=True)[:cap]
                    sel = torch.zeros_like(sel).index_fill_(0, idx, True)
                if bool(sel.any()):
                    sig_px = _screen_sigma(xyz, log_s, quat, views[0])
                    sel_idx = sel.nonzero().squeeze(1)
                    big = sig_px[sel_idx] > 6.0
                    big_idx, small_idx = sel_idx[big], sel_idx[~big]
                    add = []
                    if len(small_idx):                      # duplicate
                        add.append([xyz[small_idx].clone(), rgb[small_idx].clone(),
                                    logit_o[small_idx].clone(), log_s[small_idx].clone(),
                                    quat[small_idx].clone(), small_idx])
                    if len(big_idx):                        # split along largest axis
                        s_old = log_s[big_idx].exp()
                        axis = torch.zeros(len(big_idx), 3, device=device)
                        kmax = s_old.argmax(1)
                        axis[torch.arange(len(big_idx), device=device), kmax] = 1.0
                        off = axis * s_old.max(1, keepdim=True).values * 0.7
                        add.append([torch.cat([xyz[big_idx] + off, xyz[big_idx] - off]),
                                    rgb[big_idx].clone().repeat(2, 1),
                                    logit_o[big_idx].clone().repeat(2),
                                    (log_s[big_idx] - np.log(1.6)).repeat(2, 1),
                                    quat[big_idx].clone().repeat(2, 1), big_idx])
                    xyz = torch.cat([xyz, torch.cat([a[0] for a in add])])
                    rgb = torch.cat([rgb, torch.cat([a[1] for a in add])])
                    logit_o = torch.cat([logit_o, torch.cat([a[2] for a in add])])
                    log_s = torch.cat([log_s, torch.cat([a[3] for a in add])])
                    quat = torch.cat([quat, torch.cat([a[4] for a in add])])
                    n_new = xyz.shape[0] - grad_acc.shape[0]
                    grad_acc = torch.cat([grad_acc, torch.zeros(n_new, device=device)])

        # ---- prune near-transparent ghosts late in training
        if (dens_from <= it <= dens_until and (it - dens_from) % dens_every == 0
                and it >= dens_from + (dens_until - dens_from) // 2 and xyz.shape[0] > 1000):
            with torch.no_grad():
                keep = torch.sigmoid(logit_o) > 0.005
                if 0.5 < float(keep.float().mean()) < 0.98:
                    xyz, rgb = xyz[keep], rgb[keep]
                    logit_o, log_s, quat = logit_o[keep], log_s[keep], quat[keep]
                    grad_acc = grad_acc[keep]
                    opt.m = [m[keep] if m.shape[:1] == keep.shape else m for m in opt.m]
                    opt.v = [v[keep] if v.shape[:1] == keep.shape else v for v in opt.v]

        # ---- opacity reset halfway: ghosts die, real splats re-harden
        if it == max(1, iters // 2):
            with torch.no_grad():
                logit_o = logit_o.clamp(max=float(np.log(0.01 / 0.99)))

        if (it + 1) % eval_every == 0 or it == iters - 1:
            ps = evaluate()
            if ps > best["psnr"]:
                best = dict(psnr=ps, state=snapshot())
            if verbose:
                print(f"[splat_gpu] iter {it + 1}/{iters} N={xyz.shape[0]} psnr {ps:.2f}")

    if best["state"] is None:
        best = dict(psnr=evaluate(), state=snapshot())
    g = best["state"]
    g["psnr"] = best["psnr"]
    return g


@torch.no_grad()
def render(g: dict, pose, bg=None, device=None) -> np.ndarray:
    """Render a splat dict (read_splat_ply layout, optional "sh") from pose; HxWx3 float [0,1]."""
    device = device or pick_device()
    view = dict(K=torch.as_tensor(np.asarray(pose.K, np.float32), device=device),
                R=torch.as_tensor(np.asarray(pose.R, np.float32), device=device),
                t=torch.as_tensor(np.asarray(pose.t, np.float32), device=device),
                h=int(pose.height), w=int(pose.width))
    xyz = torch.as_tensor(np.asarray(g["xyz"], np.float32), device=device)
    rgb = torch.as_tensor(np.asarray(g["rgb"], np.float32), device=device)
    opacity = torch.as_tensor(np.asarray(g["opacity"], np.float32), device=device)
    scales = torch.as_tensor(np.clip(np.asarray(g["scales"], np.float32), 1e-9, None), device=device)
    rots = torch.as_tensor(np.asarray(g["rots"], np.float32), device=device)
    bg = torch.as_tensor(np.asarray(bg if bg is not None else (0, 0, 0), np.float32), device=device)
    clamp_rgb = True
    sh = g.get("sh")
    if sh is not None and np.asarray(sh).ndim == 3 and np.asarray(sh).shape[1] > 1:
        from parallax.splat_sh import eval_sh_color
        sh_t = torch.as_tensor(np.asarray(sh, np.float32), device=device)
        dirs = xyz - torch.as_tensor(np.asarray(pose.center, np.float32), device=device)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        rgb = eval_sh_color(round(sh_t.shape[1] ** 0.5) - 1, sh_t, dirs)
        clamp_rgb = False
    img, _ = rasterize(xyz, rgb, opacity, scales.log(), rots, view, bg, clamp_rgb=clamp_rgb)
    return img.cpu().numpy()
