"""3DGS training and rendering with the gsplat library (CUDA).

Used by backend "local" when torch.cuda.is_available() and gsplat is importable
(`pip install gsplat`; it JIT-compiles its CUDA kernels on first import), and by
backend "modal" (parallax.splat_modal ships this module to a Modal GPU). The
hand-written trainer in parallax.splat_gpu stays the fallback for MPS/CPU, and
parallax.splat_np the CPU fallback.

Standard 3DGS training loop: per-parameter Adam, INRIA-style densify/prune
(gsplat.strategy.DefaultStrategy, hard-capped at max_gaussians), periodic
opacity reset, SH degree 0-3 ramped up like INRIA. SH is evaluated here with
parallax.splat_sh (INRIA world-space directions) and passed to gsplat as
precomputed per-gaussian colors, so the trained coefficients are exactly the
standard INRIA .ply convention (parallax.splat_io writes f_dc_/f_rest_).
Loss: 0.8 * L1 + 0.2 * (1 - SSIM). Report: training PSNR, and held-out PSNR
when `val_images` is given.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from parallax.splat_sh import C0, eval_sh_color, num_sh_coeffs


def available() -> bool:
    """True when training/rendering through gsplat is possible (CUDA + gsplat)."""
    try:
        import gsplat  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ helpers

def _views(images: dict, poses: dict, device) -> list[dict]:
    out = []
    for cid, img in sorted(images.items()):
        p = poses[cid]
        target = torch.as_tensor(np.asarray(img, np.float32) / 255.0, device=device)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = np.asarray(p.R, np.float32)
        w2c[:3, 3] = np.asarray(p.t, np.float32)
        out.append(dict(
            id=cid,
            target=target,
            viewmat=torch.as_tensor(w2c, device=device),
            K=torch.as_tensor(np.asarray(p.K, np.float32), device=device),
            center=torch.as_tensor(np.asarray(p.center, np.float32), device=device),
            w=int(p.width), h=int(p.height)))
    return out


def _nn_scale(points: np.ndarray) -> np.ndarray:
    """Mean distance to the nearest neighbour (scene-appropriate init scale)."""
    from scipy.spatial import cKDTree
    if len(points) < 2:
        return np.full(len(points), 0.01, np.float32)
    d, _ = cKDTree(points).query(points, k=2)
    return np.maximum(d[:, 1].astype(np.float32), 1e-4)


def _ssim(img: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean SSIM of two (h, w, 3) images in [0, 1] (gaussian window, INRIA-style).
    Differentiable in `img`; ~0.24 on random pairs, ~1 on identical images."""
    import torch.nn.functional as F

    x1 = img[None].permute(0, 3, 1, 2)
    x2 = target[None].permute(0, 3, 1, 2).detach()
    if x1.shape[-2] < 11 or x1.shape[-1] < 11:
        return torch.ones((), device=img.device, dtype=img.dtype)
    n = 11
    g = torch.tensor([float(np.exp(-(i - n // 2) ** 2 / (2 * 1.5 ** 2))) for i in range(n)],
                     device=img.device, dtype=img.dtype)
    g = (g / g.sum())
    win = (g[:, None] @ g[None, :]).expand(3, 1, n, n).contiguous()

    def blur(x):
        return F.conv2d(x, win, padding=n // 2, groups=3)

    mu1, mu2 = blur(x1), blur(x2)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    sigma1_sq = blur(x1 * x1) - mu1_sq
    sigma2_sq = blur(x2 * x2) - mu2_sq
    sigma12 = blur(x1 * x2) - mu1_mu2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / \
        ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return s.mean()


def _make_capped_strategy(max_gaussians: int, **kwargs):
    """gsplat DefaultStrategy whose growth stops at max_gaussians (pruning continues)."""
    from gsplat.strategy import DefaultStrategy

    class _Capped(DefaultStrategy):
        def _grow_gs(self, params, optimizers, state, step):
            if len(params["means"]) >= max_gaussians:
                return 0, 0
            return super()._grow_gs(params, optimizers, state, step)

    kwargs.setdefault("absgrad", True)
    return _Capped(**kwargs)


# ------------------------------------------------------------------ training

def train(images: dict, poses: dict, points: np.ndarray, colors: np.ndarray,
          iters: int = 7000, max_gaussians: int = 300_000, sh_degree: int = 3,
          time_budget_s: float | None = None, verbose: bool = False, device=None,
          val_images: dict | None = None) -> dict:
    """3DGS training with gsplat. Returns the gaussian dict of parallax.splat_gpu.train
    plus "sh" (N, K, 3) INRIA coefficients, "sh_degree" and "val_psnr".

    images/poses: training views; points/colors: init splats; iters: optimizer steps;
    max_gaussians: hard cap on the splat count (init points are subsampled, growth
    stops at the cap and the excess is pruned by opacity); sh_degree: 0-3, ramped up
    INRIA-style; val_images: optional held-out views (cam_id -> HxWx3 uint8, poses
    must be in `poses`) used only to report held-out PSNR.
    """
    import gsplat

    device = device or pick_device()
    t_start = time.time()
    iters = max(1, int(iters))
    sh_degree = max(0, min(3, int(sh_degree)))
    views = _views(images, poses, device)
    val_views = _views(val_images, poses, device) if val_images else []
    K = num_sh_coeffs(sh_degree)

    xyz_np = np.asarray(points, np.float32).copy()
    col_np = np.asarray(colors, np.float32).copy()
    if col_np.dtype == np.uint8 or (col_np.size and col_np.max() > 1.5):
        col_np = (col_np / 255.0).astype(np.float32)
    col_np = np.clip(col_np, 0.0, 1.0)
    if len(xyz_np) > max_gaussians:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(xyz_np), max_gaussians, replace=False)
        xyz_np, col_np = xyz_np[idx], col_np[idx]
    if len(xyz_np) == 0:
        raise ValueError("train: no init points")

    scene_scale = float(np.linalg.norm(xyz_np.max(0) - xyz_np.min(0))) or 1.0
    s_init = np.clip(_nn_scale(xyz_np), 1e-4, 0.5 * scene_scale)
    N0 = len(xyz_np)

    dc_np = ((col_np - 0.5) / C0).astype(np.float32).reshape(N0, 1, 3)
    params = {
        "means": torch.nn.Parameter(torch.as_tensor(xyz_np, device=device)),
        "quats": torch.nn.Parameter(torch.tile(torch.tensor([1.0, 0.0, 0.0, 0.0], device=device), (N0, 1))),
        "scales": torch.nn.Parameter(torch.as_tensor(np.log(s_init)[:, None].repeat(3, 1), device=device)),
        "opacities": torch.nn.Parameter(torch.full((N0,), float(np.log(0.1 / 0.9)), device=device)),
        "sh0": torch.nn.Parameter(torch.as_tensor(dc_np, device=device)),
        "shN": torch.nn.Parameter(torch.zeros((N0, K - 1, 3), device=device)),
    }
    lrs = dict(means=1.6e-4, quats=1e-3, scales=5e-3, opacities=5e-2,
               sh0=2.5e-3, shN=2.5e-3 / 20.0)
    optimizers = {k: torch.optim.Adam([{"params": [v], "lr": lrs[k]}]) for k, v in params.items()}
    bg = torch.full((3,), 0.5, device=device)

    strategy = _make_capped_strategy(
        max_gaussians=max_gaussians, verbose=verbose, prune_opa=0.005,
        grow_grad2d=0.0002, refine_start_iter=min(500, iters // 4),
        refine_stop_iter=max(2, int(iters * 0.75)), reset_every=3000, refine_every=100)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale)

    eval_every = max(50, iters // 10)
    best = dict(psnr=-1e9, state=None, val=None)
    rng = np.random.default_rng(0)
    deg_step = 1000                   # INRIA: one SH degree per 1000 steps

    def render_view(view, deg):
        sh = torch.cat([params["sh0"], params["shN"]], dim=1)
        dirs = params["means"] - view["center"]
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        rgb = eval_sh_color(deg, sh, dirs)
        colors, alphas, info = gsplat.rasterization(
            params["means"], params["quats"], params["scales"].exp(),
            params["opacities"].sigmoid(), rgb[None],
            view["viewmat"][None], view["K"][None], view["w"], view["h"],
            backgrounds=bg, packed=True, absgrad=True)
        return colors[0, ..., :3], alphas[0], info

    @torch.no_grad()
    def estimate_bg():
        nonlocal bg
        samples = []
        for view in views:
            img, alphas, _ = render_view(view, sh_degree)
            m = alphas[..., 0] < 0.5
            if bool(m.any()):
                samples.append(view["target"][m])
        if samples:
            cand = torch.cat(samples).median(dim=0).values
            if torch.isfinite(cand).all():
                bg.copy_(cand)

    @torch.no_grad()
    def psnr_of(view):
        img, _, _ = render_view(view, sh_degree)
        mse = ((img - view["target"]) ** 2).mean().clamp_min(1e-9)
        return float(10.0 * torch.log10(1.0 / mse))

    def snapshot():
        sh = torch.cat([params["sh0"], params["shN"]], dim=1).detach().cpu().numpy()
        return dict(
            xyz=params["means"].detach().cpu().numpy(),
            rgb=np.clip(sh[:, 0] * C0 + 0.5, 0.0, 1.0),
            opacity=params["opacities"].detach().sigmoid().cpu().numpy(),
            scales=params["scales"].detach().exp().cpu().numpy(),
            rots=params["quats"].detach().cpu().numpy(),
            sh=sh, sh_degree=sh_degree, bg=bg.detach().cpu().numpy())

    @torch.no_grad()
    def evaluate():
        ps = [psnr_of(v) for v in views]
        val = float(np.mean([psnr_of(v) for v in val_views])) if val_views else None
        return float(np.mean(ps)), val

    for step in range(iters):
        if time_budget_s is not None and time.time() - t_start > time_budget_s:
            if verbose:
                print(f"[splat_gsplat] time budget reached at step {step}")
            break
        view = views[int(rng.integers(len(views)))]
        optimizers["means"].param_groups[0]["lr"] = 1.6e-4 * (0.01 ** (step / iters))
        deg = min(sh_degree, step // deg_step)

        img, alphas, info = render_view(view, deg)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss = 0.8 * (img - view["target"]).abs().mean() + 0.2 * (1.0 - _ssim(img, view["target"]))
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=True)
        for opt in optimizers.values():
            opt.step()
        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)

        if (step + 1) % eval_every == 0 or step == iters - 1:
            estimate_bg()
            ps, val = evaluate()
            if ps > best["psnr"]:
                best = dict(psnr=ps, state=snapshot(), val=val)
            if verbose:
                print(f"[splat_gsplat] step {step + 1}/{iters} N={len(params['means'])} "
                      f"train_psnr {ps:.2f}")

    # growth (split) can overshoot by one refine step: enforce the cap on the result
    g = best["state"] if best["state"] is not None else snapshot()
    if len(g["xyz"]) > max_gaussians:
        keep = np.argsort(-g["opacity"])[:max_gaussians]
        for k in ("xyz", "rgb", "opacity", "scales", "rots", "sh"):
            g[k] = g[k][keep]

    g["psnr"] = best["psnr"] if best["state"] is not None else evaluate()[0]
    if val_views:
        g["val_psnr"] = best["val"] if best["val"] is not None else evaluate()[1]
        print(f"[splat_gsplat] held-out PSNR {g['val_psnr']:.2f} "
              f"({len(val_views)} view{'s' if len(val_views) > 1 else ''})")
    if verbose:
        print(f"[splat_gsplat] done: N={len(g['xyz'])} sh_degree={g['sh_degree']} "
              f"train_psnr={g['psnr']:.2f}")
    return g


# ------------------------------------------------------------------ rendering

@torch.no_grad()
def render(g: dict, pose, bg=None, device=None) -> np.ndarray:
    """Render a splat dict (read_splat_ply layout, optional "sh") from pose; HxWx3 [0,1]."""
    import gsplat

    device = device or pick_device()
    h, w = int(pose.height), int(pose.width)
    bg_t = np.asarray(bg if bg is not None else (0, 0, 0), np.float32)
    xyz_np = np.asarray(g["xyz"], np.float32)
    if len(xyz_np) == 0:
        return np.tile(bg_t, (h, w, 1))

    xyz = torch.as_tensor(xyz_np, device=device)
    quats = torch.as_tensor(np.asarray(g["rots"], np.float32), device=device)
    scales = torch.as_tensor(np.clip(np.asarray(g["scales"], np.float32), 1e-9, None), device=device)
    opacities = torch.as_tensor(np.asarray(g["opacity"], np.float32), device=device)
    center = torch.as_tensor(np.asarray(pose.center, np.float32), device=device)
    sh = g.get("sh")
    sh = sh if sh is not None and np.asarray(sh).ndim == 3 and np.asarray(sh).shape[1] > 1 else None
    if sh is not None:
        sh_t = torch.as_tensor(np.asarray(sh, np.float32), device=device)
        deg = round(sh_t.shape[1] ** 0.5) - 1
        dirs = xyz - center
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        rgb = eval_sh_color(deg, sh_t, dirs)
    else:
        rgb = torch.as_tensor(np.asarray(g["rgb"], np.float32), device=device)

    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = np.asarray(pose.R, np.float32)
    w2c[:3, 3] = np.asarray(pose.t, np.float32)
    colors, _, _ = gsplat.rasterization(
        xyz, quats, scales, opacities, rgb[None],
        torch.as_tensor(w2c, device=device)[None],
        torch.as_tensor(np.asarray(pose.K, np.float32), device=device)[None],
        w, h, backgrounds=torch.as_tensor(bg_t, device=device), packed=True)
    return colors[0, ..., :3].cpu().numpy()
