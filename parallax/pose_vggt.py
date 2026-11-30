"""Learned pose estimation with VGGT (https://github.com/facebookresearch/vggt).

Two entry points:
- estimate_modal(images): runs VGGT on a Modal GPU (GPU type from env PARALLAX_GPU, default T4),
  weights cached in the `parallax-weights` Modal volume. If VGGT cannot be loaded/run there,
  the job degrades to the classic SfM pipeline on the same Modal machine.
- estimate_local(images): VGGT on the local GPU via torch (CUDA, then Apple MPS), weights cached
  under ~/.cache/parallax. Used by backend='local'/'auto' when a local GPU is present.

VGGT predicts camera-to-world extrinsics + intrinsics for all images at once, plus per-pixel
world points. Camera convention is OpenCV (x right, y down, z forward), matching parallax.types.
The c2w/w2c orientation of the returned extrinsics is verified at runtime with a cheirality test
against the predicted points instead of hard-coding an assumption.
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

from parallax.types import CameraPose, PoseResult

WEIGHTS_NAME = "VGGT-1B.pt"
# facebookresearch/VGGT-1B is gated (401 without a token); facebook/VGGT-1B hosts the same
# checkpoint (file model.pt) openly.
WEIGHTS_URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
MAX_SIDE = 518          # VGGT input canvas cap (multiples of the 14px DINOv2 patch)
MAX_POINTS = 30000      # cap on the returned world point cloud
MAX_DIST_PERCENTILE = 97.0   # drop the far tail (sky/void junk) per camera


# --------------------------------------------------------------------------- inference core


def _load_vggt(weights_path: str, device: str):
    """Build VGGT-1B and load cached weights; raise if the package/weights are unusable."""
    import torch
    try:
        from vggt.models.vggt import VGGT
    except ImportError:
        sys.path.insert(0, "/vggt")           # fallback: repo cloned without installation
        from vggt.models.vggt import VGGT
    model = VGGT()
    sd = torch.load(str(weights_path), map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing and len(missing) > 16:  # a handful of head buffers is fine, mass is not
        raise RuntimeError(f"VGGT weights did not match the model: {len(missing)} missing keys")
    if unexpected:
        print(f"vggt: {len(unexpected)} unexpected weight keys ignored", flush=True)
    return model.to(device).eval()


def _prep_images(images: dict[str, np.ndarray]):
    """Resize each image (patch-aligned) onto one common zero-padded canvas.

    Returns (per-image info, canvas float32 (S,H,W,3), canvas uint8 colors, valid-pixel mask)."""
    import cv2
    info = []
    for cam_id in sorted(images):
        img = images[cam_id]
        h, w = img.shape[:2]
        s = min(MAX_SIDE / max(h, w), 1.0)
        rw = max(14, int(round(w * s / 14)) * 14)
        rh = max(14, int(round(h * s / 14)) * 14)
        small = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA) if (rw, rh) != (w, h) else img
        info.append(dict(id=cam_id, w=w, h=h, rw=rw, rh=rh, img=small))

    cw = int(np.ceil(max(f["rw"] for f in info) / 14)) * 14   # common canvas
    ch = int(np.ceil(max(f["rh"] for f in info) / 14)) * 14
    canvas = np.zeros((len(info), ch, cw, 3), np.float32)
    colors = np.zeros((len(info), ch, cw, 3), np.uint8)
    mask = np.zeros((len(info), ch, cw), bool)
    for i, f in enumerate(info):
        top, left = (ch - f["rh"]) // 2, (cw - f["rw"]) // 2
        canvas[i, top:top + f["rh"], left:left + f["rw"]] = f["img"]
        colors[i, top:top + f["rh"], left:left + f["rw"]] = f["img"]
        mask[i, top:top + f["rh"], left:left + f["rw"]] = True
        f.update(pad_left=left, pad_top=top)
    return info, canvas, colors, mask


def _w2c(extr: np.ndarray, c2w: bool) -> tuple[np.ndarray, np.ndarray]:
    """4x4 extrinsic -> world->camera (R, t); camera center preserved, R re-orthonormalized."""
    if c2w:
        R = extr[:3, :3].T
        t = -R @ extr[:3, 3]
    else:
        R, t = extr[:3, :3], extr[:3, 3]
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0:          # reflection guard: consumers expect det(R) == 1
        u[:, -1] *= -1
        R = u @ vt
    return R, t


def _infer(images: dict[str, np.ndarray], model, device: str) -> PoseResult:
    """Run VGGT on all images; return poses (in original image coordinates) + world points."""
    import torch
    info, canvas, colors, mask = _prep_images(images)
    S = len(info)
    tensor = torch.from_numpy(canvas).permute(0, 3, 1, 2).to(device)  # (S,3,H,W) float32 0..1
    use_amp = device.startswith("cuda")
    with torch.no_grad(), torch.autocast(device_type=device.split(":")[0], dtype=torch.float16,
                                         enabled=use_amp):
        pred = model(tensor.unsqueeze(0))

    if "extrinsics" in pred:
        extr_t, intr_t = pred["extrinsics"], pred["intrinsics"]
    else:  # official VGGT API: decode the pose encoding (w2c 3x4 OpenCV, K in input pixels)
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        extr_t, intr_t = pose_encoding_to_extri_intri(pred["pose_enc"].float(), tensor.shape[-2:])
    extr = np.asarray(extr_t[0].float().cpu(), np.float64)
    if extr.shape[-2:] == (3, 4):
        extr = np.concatenate([extr, np.tile([[[0, 0, 0, 1.0]]], (extr.shape[0], 1, 1))], 1)
    intr = np.asarray(intr_t[0].float().cpu(), np.float64)                # (S,3,3)
    pts = np.asarray(pred["points" if "points" in pred else "world_points"][0].float().cpu(), np.float64)
    if extr.shape[0] != S:
        raise RuntimeError(f"VGGT returned {extr.shape[0]} poses for {S} images")
    ch, cw = canvas.shape[1:3]
    if pts.ndim == 3:
        pts = pts.reshape(S, ch, cw, 3)
    elif pts.ndim != 4 or pts.shape[1:3] != (ch, cw):
        raise RuntimeError(f"unexpected VGGT points shape {pts.shape}")

    # Runtime check: are the extrinsics camera-to-world or world-to-camera? Pick the
    # orientation under which the predicted points sit in front of the cameras.
    xyz = pts.reshape(S, -1, 3)
    votes = 0
    for i in range(S):
        ok = np.isfinite(xyz[i]).all(-1) & (xyz[i] != 0).any(-1)
        X = xyz[i][ok]
        if len(X) == 0:
            continue
        R, t = _w2c(extr[i], c2w=True)
        z = (X @ R.T + t)[:, 2]
        votes += (z > 0).sum() - (z <= 0).sum()
    c2w = votes >= 0

    poses, centers = {}, []
    for i, f in enumerate(info):
        R, t = _w2c(extr[i], c2w)
        s = f["rw"] / f["w"]                  # canvas -> original pixel scale
        K = intr[i].copy()
        K[0, 0] /= s; K[1, 1] /= s
        K[0, 2] = (K[0, 2] - f["pad_left"]) / s
        K[1, 2] = (K[1, 2] - f["pad_top"]) / s
        K[2, :2] = 0.0; K[2, 2] = 1.0
        if K[0, 0] < 10 or K[1, 1] < 10:      # normalized intrinsics: rescale to pixels
            K[0, 0] *= f["w"]; K[1, 1] *= f["w"]; K[0, 2] *= f["w"]; K[1, 2] *= f["w"]
        poses[f["id"]] = CameraPose(f["id"], K, R, t, f["w"], f["h"])
        centers.append(-R.T @ t)

    # world point cloud: subsample per camera, drop padded pixels and the far tail
    step = max(1, int(np.ceil(np.sqrt(S * cw * ch / MAX_POINTS))))
    out_pts, out_col = [], []
    for i in range(S):
        grid = pts[i][::step, ::step].reshape(-1, 3)
        col = colors[i][::step, ::step].reshape(-1, 3)
        ok = mask[i][::step, ::step].ravel() & np.isfinite(grid).all(-1)
        d = np.linalg.norm(grid - centers[i], axis=-1)
        if ok.sum():
            ok &= d < np.percentile(d[ok], MAX_DIST_PERCENTILE)
        out_pts.append(grid[ok])
        out_col.append(col[ok])
    return PoseResult(poses, np.concatenate(out_pts), np.concatenate(out_col).astype(np.uint8))


def _download_weights(dest: str) -> str:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"vggt: downloading weights to {dest}", flush=True)
        urllib.request.urlretrieve(WEIGHTS_URL, dest)
    return str(dest)


# --------------------------------------------------------------------------- modal backend


_MODAL_GPU = {"T4": "T4", "L4": "L4", "A10G": "A10G", "A100": "A100-40GB", "A100-40GB": "A100-40GB",
              "A100-80GB": "A100-80GB", "L40S": "L40S", "H100": "H100"}


def _modal_image():
    import modal
    py = f"{sys.version_info.major}.{sys.version_info.minor}"  # match the caller's interpreter
    return (modal.Image.debian_slim(python_version=py)
            .apt_install("git", "libgl1", "libglib2.0-0")  # vggt's pip pull needs libGL for cv2
            .pip_install("torch", "torchvision", "numpy", "scipy", "opencv-python-headless",
                         "einops", "timm", "matplotlib", "hydra-core")
            .run_commands("pip install git+https://github.com/facebookresearch/vggt "
                          "|| git clone --depth 1 https://github.com/facebookresearch/vggt /vggt")
            .add_local_dir(str(Path(__file__).parent), remote_path="/root/parallax"))


def estimate_modal(images: dict[str, np.ndarray]) -> PoseResult:
    """VGGT on a Modal GPU (GPU type from env PARALLAX_GPU, default T4)."""
    import modal
    gpu = os.environ.get("PARALLAX_GPU", "T4").upper()
    volume = modal.Volume.from_name("parallax-weights", create_if_missing=True)
    app = modal.App("parallax-pose")

    @app.function(image=_modal_image(), gpu=_MODAL_GPU.get(gpu, "T4"), timeout=600,
                  volumes={"/weights": volume}, serialized=True)
    def _vggt_run(images: dict) -> PoseResult:
        import torch
        sys.path.insert(0, "/root")
        from parallax import pose_vggt
        try:
            weights = pose_vggt._download_weights("/weights/" + pose_vggt.WEIGHTS_NAME)
            import modal as _modal  # persist the freshly downloaded weights
            _modal.Volume.from_name("parallax-weights").commit()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = pose_vggt._load_vggt(weights, device)
            return pose_vggt._infer(images, model, device)
        except Exception as e:  # VGGT unusable on this job: classic SfM on the same machine
            print(f"vggt unavailable ({e!r}); falling back to classic SfM", flush=True)
            try:
                from parallax.pose_sfm import estimate_sfm
                return estimate_sfm(images)
            except Exception as e2:
                raise RuntimeError(f"VGGT failed ({e!r}); the classic-SfM fallback failed "
                                   f"too ({e2!r})") from e2

    with app.run():
        return _vggt_run.remote(images)


# --------------------------------------------------------------------------- local backend


def estimate_local(images: dict[str, np.ndarray]) -> PoseResult:
    """VGGT on the local GPU (CUDA, else Apple MPS via torch)."""
    import torch
    device = "cuda" if torch.cuda.is_available() else \
        ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    cache = Path(os.environ.get("PARALLAX_CACHE", "~/.cache/parallax")).expanduser()
    model = _load_vggt(_download_weights(str(cache / WEIGHTS_NAME)), device)
    return _infer(images, model, device)
