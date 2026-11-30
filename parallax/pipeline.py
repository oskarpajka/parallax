"""End-to-end pipeline (written in the integration phase).

python -m parallax.pipeline --place place.json --out results/<slug> [--minutes 10] [--synthetic]
  place.json: {"name": ..., "cams": [{"id"|"name", "url", ...}]}

Steps: grab -> sync -> static background -> blur -> pose -> splat -> scene.json (viewer contract,
see viewer/README.md), plus the frames and a copy of the viewer app so the output directory is a
self-contained bundle: serve it and open viewer/index.html?scene=../scene.json.

Privacy: every image written to disk (static background, splat training views, viewer frames)
goes through the blur module first; nothing is identified or tracked.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import socketserver
import threading
import http.server
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

from parallax.background import extract_background
from parallax.blur import blur_sensitive
from parallax.camselect import select_cameras
from parallax.grabber import CameraSource, GrabError, detect_kind, grab_frames
from parallax.pose import estimate_poses
from parallax.projection import projector_uniforms
from parallax.splat import train_splats
from parallax.sync import align, estimate_clock_offsets
from parallax.types import Frame

__all__ = ["run", "main"]

_LIVE_REFRESH_S = 5.0
_JPEG_QUALITY = 92
_MIN_CAMS = 2


def run(place: dict, out_dir: str, minutes: float = 10, pose_backend: str = "auto",
        splat_iters: int | None = None,
        splat_backend: str = "auto", blur_backend: str = "auto", frames_per_cam: int = 30,
        resume: bool = False, grab_only: bool = False, max_cams: int | None = None,
        probe_frames: int = 5, probe_interval_s: float = 6.0,
        max_gaussians: int | None = None, splat_scale: float | None = None) -> str:
    """Run everything, return path to scene.json (or the frame cache when grab_only).

    resume: when a frame cache from an earlier grab exists in out_dir, reuse it and skip
    grabbing entirely; the cached frames are already blurred, so nothing private is ever
    stored or re-exposed.
    grab_only: stop after grabbing + blurring + caching the frames.
    max_cams: when set, first probe every camera and keep only the live, mutually
    overlapping subset (stale/looping/dead feeds and duplicates are dropped) before the
    full grab; the selection report is written to out_dir/selection.json.
    """
    if not isinstance(place, dict) or not place.get("cams"):
        raise ValueError("place needs a non-empty 'cams' list")
    minutes = max(float(minutes), 0.01)
    frames_per_cam = max(1, int(frames_per_cam))
    out = Path(out_dir)
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    selection_report = None
    if max_cams is not None and not resume:
        max_cams = max(int(max_cams), _MIN_CAMS)
        sel = select_cameras(place, max_cams=max_cams, probe_frames=probe_frames,
                             probe_interval_s=probe_interval_s, blur_backend=blur_backend)
        place = {**place, "cams": sel.cams}
        selection_report = sel.report
        print(f"selection: kept {len(sel.cams)} of {sel.report['n_input']} cameras: "
              f"{sel.report['selected']}")
        for d in sel.report["dropped"]:
            print(f"selection: dropped {d}")
    if selection_report is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "selection.json").write_text(json.dumps(selection_report, indent=1))

    sources = _sources(place)
    cache_dir = out / "cache"
    if resume and (cache_dir / "cache.json").exists():
        frames_by_cam = _load_cache(cache_dir)
        groups = _align_frames(frames_by_cam)
    else:
        frames_by_cam, groups = _grab_and_sync(sources, minutes, frames_per_cam)
        # privacy: every frame is blurred before anything can reach disk or a training view
        frames_by_cam = {cid: [replace(f, image=blur_sensitive(f.image, backend=blur_backend)[0])
                               for f in fs]
                         for cid, fs in frames_by_cam.items()}
        _save_cache(cache_dir, frames_by_cam)
        if grab_only:
            return str(cache_dir / "cache.json")

    # static background per camera (temporal mode over all frames)
    backgrounds = {cid: extract_background([f.image for f in fs])
                    for cid, fs in frames_by_cam.items()}
    # second blur pass on the composites (inputs are already blurred: cheap, belt and braces)
    blurred = {cid: blur_sensitive(bg, backend=blur_backend)[0] for cid, bg in backgrounds.items()}
    for cid, bg in blurred.items():  # blurred static background per camera, part of the result
        Image.fromarray(bg).save(frames_dir / f"{cid}_bg.jpg", "JPEG", quality=_JPEG_QUALITY)
    current = {cid: f.image for cid, f in _current_group(frames_by_cam, groups).items()}

    poses = _estimate_poses_robust(blurred, pose_backend)
    if len(poses.poses) < _MIN_CAMS:
        raise RuntimeError(f"pose estimation registered only {len(poses.poses)} camera(s); "
                           f"need >= {_MIN_CAMS}")

    iters = max(30, int(splat_iters)) if splat_iters else max(30, min(2000, int(minutes * 150)))
    ply_path = out / "scene.ply"
    scale = splat_scale if splat_scale is not None else _default_splat_scale(splat_backend)
    views, view_poses = _splat_views(blurred, poses.poses, scale)
    print(f"splat: training on {len(views)} views at scale {scale:.2f} "
          f"({next(iter(views.values())).shape[1]}px wide), "
          f"max_gaussians={max_gaussians or _default_max_gaussians(splat_backend)}")
    train_splats(views, view_poses, poses.points, poses.colors, str(ply_path),
                 iters=iters, backend=splat_backend,
                 max_gaussians=max_gaussians or _default_max_gaussians(splat_backend))

    scene = _scene_json(place.get("name") or "scene", sources, poses.poses, current, out)
    scene_path = out / "scene.json"
    scene_path.write_text(json.dumps(scene, indent=1))
    _copy_viewer(out)
    return str(scene_path)


_SPLAT_CAPS = {"T4": 100_000, "L4": 200_000, "A10G": 200_000, "RTX8GB": 150_000}


def _default_max_gaussians(splat_backend: str) -> int:
    """Splat-count cap that fits the training GPU's memory. 300k gaussians OOM a 16 GB
    T4 (and an 8 GB consumer RTX); scale down unless the caller overrides --max-gaussians."""
    backend = (splat_backend or "auto").lower()
    if backend in ("cpu", "numpy"):
        return 300_000
    gpu = (os.environ.get("PARALLAX_GPU") or "").strip().upper()
    if backend == "modal" and gpu in _SPLAT_CAPS:
        return _SPLAT_CAPS[gpu]
    return 150_000  # local/auto: safe for an 8 GB RTX 3060 Ti


def _default_splat_scale(splat_backend: str) -> float:
    """Training-view downscale for splat training. The rasteriser's memory grows with
    pixels-per-gaussian; full-resolution views OOM 16 GB T4s (and 8 GB consumer RTX)
    once the trainer grows large gaussians. A100-class GPUs keep full resolution."""
    backend = (splat_backend or "auto").lower()
    if backend in ("cpu", "numpy"):
        return 1.0
    if backend == "modal":
        return 0.5 if (os.environ.get("PARALLAX_GPU") or "").strip().upper() == "T4" else 1.0
    if backend in ("local", "auto"):
        try:
            import torch
            if torch.cuda.is_available():
                return 0.5 if torch.cuda.get_device_properties(0).total_memory < 12e9 else 1.0
        except Exception:
            pass
    return 1.0


def _splat_views(images: dict[str, np.ndarray], poses, scale: float):
    """Training views downscaled by `scale` with matching intrinsics (world geometry is
    untouched; the trained gaussians stay valid at any resolution)."""
    scale = min(1.0, max(0.1, float(scale)))
    if scale >= 1.0:
        return {cid: images[cid] for cid in poses}, dict(poses)
    out_img, out_pose = {}, {}
    for cid, pose in poses.items():
        img = images[cid]
        h, w = img.shape[:2]
        nw, nh = max(14, round(w * scale)), max(14, round(h * scale))
        s = nw / w
        out_img[cid] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        K = np.asarray(pose.K, float).copy()
        K[0] *= s
        K[1] *= s
        out_pose[cid] = replace(pose, K=K, width=nw, height=nh)
    return out_img, out_pose


# ------------------------------------------------------------------------- steps

def _estimate_poses_robust(images: dict[str, np.ndarray], backend: str):
    """Robust pose: try the requested backend (auto = VGGT on the local GPU, else Modal),
    then fall back to the classic CPU SfM chain. Backend failures and thin registrations
    (less than half of the cameras) both trigger the fallback; whichever result
    registers more cameras wins."""
    chain: list[str] = []
    for b in (backend, "cpu"):
        if b not in chain:
            chain.append(b)
    results = []
    for b in chain:
        try:
            res = estimate_poses(images, backend=b)
        except Exception as e:
            print(f"warning: pose backend {b!r} failed: {e}")
            continue
        results.append((len(res.poses), b, res))
        if len(res.poses) >= max(_MIN_CAMS, (len(images) + 1) // 2):
            return res
    if results:
        return max(results, key=lambda r: r[0])[2]
    raise RuntimeError("pose estimation failed on every backend")


_KINDS = ("hls", "mjpeg", "snapshot", "youtube", "page")


def _sources(place: dict) -> list[CameraSource]:
    out = []
    for i, entry in enumerate(place["cams"]):
        cam_id = str(entry.get("id") or entry.get("name") or f"cam{i}")
        url = entry.get("url")
        if not url:
            raise ValueError(f"camera {cam_id!r} has no url")
        kind = entry.get("kind")
        out.append(CameraSource(cam_id, str(url), kind=kind if kind in _KINDS else None,
                                meta={"name": entry.get("name") or cam_id}))
    if len(out) < _MIN_CAMS:
        raise ValueError(f"need at least {_MIN_CAMS} cameras, got {len(out)}")
    return out


def _grab_and_sync(sources: list[CameraSource], minutes: float,
                   frames_per_cam: int) -> tuple[dict[str, list[Frame]], list[dict[str, Frame]]]:
    """Grab frames_per_cam frames per camera (cameras in parallel within the time budget),
    correct clock offsets, and return (frames by cam, synced groups sorted by time)."""
    budget = minutes * 60.0
    interval = min(30.0, max(0.1, budget / frames_per_cam))
    timeout = max(15.0, budget * 1.1)

    got: dict[str, list[Frame]] = {}
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=min(16, len(sources))) as pool:  # I/O-bound polling
        futures = {pool.submit(grab_frames, src, frames_per_cam, interval, timeout): src
                   for src in sources}
        for fut, src in futures.items():
            frames = []
            try:
                frames = fut.result()
            except GrabError as e:
                frames = e.got_frames or []
                errors.append(f"{src.cam_id}: {e}")
            except Exception as e:  # one bad camera must not sink the run
                errors.append(f"{src.cam_id}: {e}")
            if len(frames) >= 2:
                got[src.cam_id] = list(frames)
            else:
                errors.append(f"{src.cam_id}: only {len(frames)} frame(s)")
    if len(got) < _MIN_CAMS:
        raise RuntimeError("could not grab enough cameras: " + "; ".join(errors))
    for e in errors:
        print(f"warning: dropping camera {e}")

    offsets = estimate_clock_offsets(got)
    corrected = {cid: [replace(f, t=f.t - offsets.get(cid, 0.0)) for f in fs]
                 for cid, fs in got.items()}
    return corrected, _align_frames(corrected)


def _align_frames(frames_by_cam: dict[str, list[Frame]]) -> list[dict[str, Frame]]:
    tolerance = max(0.5, _median_interval(frames_by_cam) / 2)
    return align(frames_by_cam, tolerance_s=tolerance)


def _median_interval(frames_by_cam: dict[str, list[Frame]]) -> float:
    ts = sorted(f.t for fs in frames_by_cam.values() for f in fs)
    gaps = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    return float(np.median(gaps)) if gaps else 1.0


# --------------------------------------------------------------------- frame cache

def _save_cache(cache_dir: Path, frames_by_cam: dict[str, list[Frame]]) -> None:
    """Persist the blurred frames (JPEG) with their timestamps so later stages can resume
    without re-grabbing. Frames are blurred by the caller first: nothing unblurred is
    ever written to disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"cams": {}}
    for cid, fs in frames_by_cam.items():
        entries = []
        cdir = cache_dir / cid
        cdir.mkdir(exist_ok=True)
        for i, f in enumerate(fs):
            name = f"{i:04d}.jpg"
            Image.fromarray(f.image).save(cdir / name, "JPEG", quality=_JPEG_QUALITY)
            entries.append({"f": name, "t": float(f.t)})
        manifest["cams"][cid] = {"w": int(fs[0].image.shape[1]), "h": int(fs[0].image.shape[0]),
                                "frames": entries}
    tmp = cache_dir / "cache.json.tmp"
    tmp.write_text(json.dumps(manifest))
    tmp.replace(cache_dir / "cache.json")


def _load_cache(cache_dir: Path) -> dict[str, list[Frame]]:
    """Reload a frame cache written by _save_cache (blurred frames, corrected timestamps)."""
    manifest = json.loads((cache_dir / "cache.json").read_text())
    out: dict[str, list[Frame]] = {}
    for cid, c in manifest.get("cams", {}).items():
        frames = [Frame(cid, float(e["t"]), np.asarray(Image.open(cache_dir / cid / e["f"])
                                                       .convert("RGB")))
                  for e in c.get("frames", [])]
        if len(frames) >= 2:
            out[cid] = frames
    if len(out) < _MIN_CAMS:
        raise RuntimeError(f"frame cache holds only {len(out)} usable camera(s)")
    return out


def _current_group(frames_by_cam: dict[str, list[Frame]],
                   groups: list[dict[str, Frame]]) -> dict[str, Frame]:
    """Most recent simultaneous frame per camera; falls back to each camera's newest frame."""
    current: dict[str, Frame] = dict(groups[-1]) if groups else {}
    for cid, fs in frames_by_cam.items():
        current.setdefault(cid, fs[-1])
    return current


def _scene_json(name: str, sources: list[CameraSource], poses, current: dict[str, np.ndarray],
                out: Path) -> dict:
    by_id = {s.cam_id: s for s in sources}
    cams = []
    for cam_id in poses:
        if cam_id not in current:
            continue
        src = by_id.get(cam_id)
        pose = poses[cam_id]
        Image.fromarray(current[cam_id]).save(out / "frames" / f"{cam_id}.jpg",
                                              "JPEG", quality=_JPEG_QUALITY)
        kind = "none"
        url = None
        if src is not None:
            kind = src.kind or detect_kind(src.url)
            url = src.url
        cams.append({
            **pose.to_json(),
            "name": (src.meta or {}).get("name", cam_id) if src is not None else cam_id,
            "frame": f"frames/{cam_id}.jpg",
            "live": {"type": kind, "url": url, "refresh_s": _LIVE_REFRESH_S},
            "projector": projector_uniforms(pose),
        })
    if not cams:
        raise RuntimeError("no camera ended up with both a pose and a frame")
    return {"name": name, "splat": "scene.ply", "cameras": cams}


def _copy_viewer(out: Path) -> None:
    """Make the output a self-contained viewer bundle (skipped when the app is not around)."""
    src = Path(__file__).resolve().parents[1] / "viewer"
    dst = out / "viewer"
    if not src.is_dir() or (dst / "index.html").exists():
        return
    shutil.copytree(src, dst)
    redirect = out / "index.html"
    if not redirect.exists():
        redirect.write_text(
            "<!DOCTYPE html><meta http-equiv=\"refresh\" "
            "content=\"0;url=viewer/index.html?scene=../scene.json\">\n")


# ------------------------------------------------------------------------ CLI

def _synthetic_place() -> tuple[dict, socketserver.ThreadingTCPServer]:
    """Offline demo scene: four snapshot webcams on a textured corner, served from localhost."""
    w, h = 320, 240
    fx = w / 2 / np.tan(np.radians(30))
    K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1.0]])

    def look_at(center, target, cam_id):
        center, target = np.asarray(center, float), np.asarray(target, float)
        f = target - center
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 1, 0.0])
        r /= np.linalg.norm(r)
        R = np.stack([r, np.cross(f, r), f])
        return R, -R @ center

    rng = np.random.default_rng()
    cam_defs = {}
    for i, a in enumerate(np.radians([15, 35, 55, 75])):
        R, t = look_at([-1 + 5.5 * np.cos(a), 1.7 + 0.2 * i, -1 + 5.5 * np.sin(a)],
                       [-1.2, 0.8, -1.2], f"cam{i}")
        cam_defs[f"cam{i}"] = (R, t)

    def texture(seed):
        r = np.random.default_rng(seed)
        tex = np.zeros((64, 64, 3))
        for s in (4, 8, 16, 32):
            tex += np.kron(r.random((s, s, 3)), np.ones((64 // s, 64 // s, 1))) * (64 / s ** 0.5)
        return (tex / tex.max() * 255).astype(np.uint8)

    tex = [texture(i) for i in range(3)]

    def render(cid):
        R, t = cam_defs[cid]
        C = -R.T @ t
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
        d = (R.T @ (np.linalg.inv(K) @ pix.T)).T
        img = np.full((h * w, 3), 140, np.uint8)
        best = np.full(len(d), np.inf)
        planes = [(0, 0.0, (0, 2), 0), (0, -3.0, (2, 1), 1), (2, -3.0, (0, 1), 2)]
        for ax, val, (a1, a2), ti in planes:
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = (val - C[ax]) / d[:, ax]
            P = C + tt[:, None] * d
            ok = (tt > 0) & (tt < best) & (P[:, a1] >= -3) & (P[:, a1] <= 3) \
                & (P[:, a2] >= -3) & (P[:, a2] <= 3)
            if ax != 0:
                ok &= (P[:, 0] >= 0) & (P[:, 0] <= 3)
            iu = np.clip(((P[:, a1] + 3) / 6 * 64).astype(int), 0, 63)
            iv = np.clip(((P[:, a2] + 3) / 6 * 64).astype(int), 0, 63)
            img[ok] = tex[ti][iv[ok], iu[ok]]
            best[ok] = tt[ok]
        img = img.reshape(h, w, 3).copy()
        for _ in range(3):  # movers
            bw, bh = 40, 30
            x, y = rng.integers(0, w - bw), rng.integers(0, h - bh)
            img[y:y + bh, x:x + bw] = rng.integers(0, 255, 3)
        return img

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            cid = self.path.strip("/").split(".")[0]
            if cid not in cam_defs:
                self.send_response(404)
                self.end_headers()
                return
            b = io.BytesIO()
            Image.fromarray(render(cid)).save(b, "JPEG", quality=95)
            data = b.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    place = {"name": "synthetic corner", "cams": [{"id": cid, "url": f"{url}/{cid}.jpg"}
                                                  for cid in cam_defs]}
    return place, srv


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="parallax end-to-end pipeline")
    p.add_argument("--place", help='place.json ({"name": ..., "cams": [{"id", "url"}]})')
    p.add_argument("--out", required=True, help="output directory (results/<slug>)")
    p.add_argument("--minutes", type=float, default=10, help="capture budget in minutes")
    p.add_argument("--synthetic", action="store_true", help="offline demo scene, no --place needed")
    p.add_argument("--frames-per-cam", type=int, default=60,
                   help="frames captured per camera (more = cleaner static backgrounds)")
    p.add_argument("--max-cams", type=int, default=None,
                   help="probe every camera first and keep only this many live, "
                        "mutually overlapping cameras (drops stale/looping/duplicate feeds)")
    p.add_argument("--probe-frames", type=int, default=5,
                   help="probe frames per camera used by --max-cams selection")
    p.add_argument("--max-gaussians", type=int, default=None,
                   help="splat count cap (default: fits the training GPU, e.g. 100k on T4)")
    p.add_argument("--splat-scale", type=float, default=None,
                   help="downscale splat training views (default: auto, 0.5 on <=16GB GPUs)")
    p.add_argument("--splat-iters", type=int, default=None,
                   help="splat optimizer steps (default: auto, capped at 2000)")
    p.add_argument("--pose-backend", default="auto")
    p.add_argument("--splat-backend", default="auto")
    p.add_argument("--blur-backend", default="auto")
    p.add_argument("--resume", action="store_true",
                   help="reuse the blurred frame cache in --out instead of grabbing")
    p.add_argument("--grab-only", action="store_true",
                   help="stop after grabbing + blurring + caching frames")
    args = p.parse_args(argv)

    srv = None
    if args.synthetic:
        place, srv = _synthetic_place()
    elif args.place:
        place = json.loads(Path(args.place).read_text())
    else:
        p.error("need --place or --synthetic")
    try:
        scene = run(place, args.out, minutes=args.minutes, pose_backend=args.pose_backend,
                    splat_backend=args.splat_backend, blur_backend=args.blur_backend,
                    frames_per_cam=args.frames_per_cam, resume=args.resume,
                    grab_only=args.grab_only, max_cams=args.max_cams,
                    probe_frames=args.probe_frames, max_gaussians=args.max_gaussians,
                    splat_scale=args.splat_scale, splat_iters=args.splat_iters)
    finally:
        if srv is not None:
            srv.shutdown()
    print(scene)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
