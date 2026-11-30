"""Classic incremental structure-from-motion for pose estimation (CPU: OpenCV + scipy).

Pipeline (all pixel coordinates, OpenCV camera convention, world frame = first camera):
  1. SIFT features per image (optionally downscaled for speed on large frames).
  2. Pairwise knn matching with a Lowe ratio test, then MAGSAC-verified fundamental matrices.
  3. Multi-view tracks via union-find over verified matches (tracks with a repeated camera dropped).
  4. Initial pair = most inliers; relative pose from the essential matrix (normalized coords, so
     mixed camera resolutions are handled exactly).
  5. Incremental registration of the remaining cameras with RANSAC PnP on triangulated tracks,
     interleaved with per-track triangulation from the widest-baseline observation pair.
  6. Sparse bundle adjustment (scipy) over camera focals, poses and points, then a second
     registration pass for cameras the first pass missed and a final refinement pass.

The FOV prior (60 deg, typical webcam) only seeds the focal lengths; bundle adjustment refines a
focal per camera, so scenes with a different FOV still come out right.
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix

from parallax.types import CameraPose, PoseResult

FOV_PRIOR_DEG = 60.0          # typical webcam horizontal FOV; only a seed for BA
FEATURE_MAX_SIDE = 1600       # downscale images larger than this for SIFT (speed)
MAX_SIFT_FEATURES = 8000
SIFT_CONTRAST = 0.02
MATCH_RATIO = 0.8             # Lowe ratio
F_RANSAC_PX = 1.5             # MAGSAC threshold for F verification
MIN_PAIR_INLIERS = 30         # verified matches needed to trust an image pair
MIN_PNP_CORR = 8              # 3D-2D correspondences needed to attempt PnP
PNP_RANSAC_PX = 4.0
BA_MAX_POINTS = 8000          # cap on points inside bundle adjustment
BA_SUB_POINTS = 3000          # cap for the first (pre-registration-retry) BA
FINAL_MEAN_ERR_PX = 3.0       # final per-track mean reprojection error filter
FINAL_OBS_ERR_PX = 10.0       # final per-observation error filter
BA_OBS_MAX_PX = 20.0           # observations grossly off at the BA start are dropped
TRI_OBS_ERR_PX = 12.0        # per-observation filter while triangulating during registration
TRI_MEAN_ERR_PX = 6.0
# Self-calibration: with an unknown common FOV a wrong-focal reconstruction is nearly
# self-consistent, so bundle adjustment alone cannot escape its basin. Sweep a common focal
# scale relative to the FOV prior (~35..100 deg), pick the best fit, then refine per camera.
FOCAL_SEEDS = (0.5, 0.65, 0.85, 1.0, 1.25, 1.6, 2.0)
FOCAL_REFINE = (1 / 1.15, 1.15)  # extra probes around the winning seed
SWEEP_TRACKS = 900              # track budget per sweep probe (registration needs only hundreds)
_RNG = np.random.default_rng(0)


class SfmError(RuntimeError):
    """Raised when the image set cannot be reconstructed (too few verified matches)."""


# --------------------------------------------------------------------------- features


def _extract_features(cam_id: str, img: np.ndarray) -> dict:
    h, w = img.shape[:2]
    scale = min(1.0, FEATURE_MAX_SIDE / max(h, w))
    small = img if scale >= 1.0 else cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                                                interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=MAX_SIFT_FEATURES, contrastThreshold=SIFT_CONTRAST)
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(kps) == 0:
        return dict(id=cam_id, w=w, h=h, kp=np.zeros((0, 2), np.float32), desc=None,
                    colors=np.zeros((0, 3), np.float32), f0=_prior_focal(w))
    kp = np.array([k.pt for k in kps], np.float32) / scale
    x = np.clip(np.rint(kp[:, 0]).astype(int), 0, w - 1)
    y = np.clip(np.rint(kp[:, 1]).astype(int), 0, h - 1)
    return dict(id=cam_id, w=w, h=h, kp=kp, desc=desc, colors=img[y, x].astype(np.float32),
                f0=_prior_focal(w))


def _prior_focal(w: float) -> float:
    return 0.5 * w / np.tan(np.radians(FOV_PRIOR_DEG) / 2.0)


def _K(f: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------- matching


def _match_pairs(cams: list[dict]) -> dict:
    """Return {(i, j): (idx_i, idx_j, F)} with MAGSAC-verified matches, i < j."""
    n = len(cams)
    if n <= 12:
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    else:  # many cameras: FLANN is much cheaper than brute force
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    pairs: dict = {}
    for i in range(n):
        if cams[i]["desc"] is None:
            continue
        for j in range(i + 1, n):
            if cams[j]["desc"] is None:
                continue
            raw = matcher.knnMatch(cams[i]["desc"], cams[j]["desc"], k=2)
            keep = [(m.queryIdx, m.trainIdx) for m, q in
                    ((mm[0], mm[1]) for mm in raw if len(mm) == 2)
                    if m.distance < MATCH_RATIO * q.distance]
            if len(keep) < MIN_PAIR_INLIERS:
                continue
            ii, jj = np.array(keep, np.int64).T
            p1 = np.ascontiguousarray(cams[i]["kp"][ii], np.float32).reshape(-1, 1, 2)
            p2 = np.ascontiguousarray(cams[j]["kp"][jj], np.float32).reshape(-1, 1, 2)
            F, mask = cv2.findFundamentalMat(p1, p2, cv2.USAC_MAGSAC, F_RANSAC_PX, 0.9999)
            if F is None or mask is None:
                continue
            inl = mask.ravel() > 0
            if inl.sum() < MIN_PAIR_INLIERS:
                continue
            pairs[(i, j)] = (ii[inl], jj[inl], np.asarray(F, np.float64))
    return pairs


# --------------------------------------------------------------------------- tracks


def _build_tracks(pairs: dict, cams: list[dict]) -> np.ndarray:
    """Union-find over verified matches -> list of tracks, each an (k, 2) array of (cam, kp)."""
    sizes = [len(c["kp"]) for c in cams]
    offsets = np.cumsum([0] + sizes)
    parent = np.arange(int(offsets[-1]), dtype=np.int64)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for (i, j), (ii, jj, _) in pairs.items():
        for a, b in zip(offsets[i] + ii, offsets[j] + jj):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

    by_root: dict[int, list[tuple[int, int]]] = {}
    for cam in range(len(cams)):
        for k in range(sizes[cam]):
            by_root.setdefault(find(int(offsets[cam] + k)), []).append((cam, k))

    tracks = []
    for obs in by_root.values():
        seen: dict[int, int] = {}
        ok = True
        for cam, k in sorted(obs):
            if cam in seen:            # conflicting match chain: drop the track
                ok = False
                break
            seen[cam] = k
        if ok and len(seen) >= 2:
            tracks.append(np.array(sorted(seen.items()), np.int64))
    return tracks


# --------------------------------------------------------------------------- reconstruction


class _Recon:
    def __init__(self, cams: list[dict], tracks: np.ndarray):
        self.cams = cams
        self.tracks = tracks
        self.n = len(cams)
        self.R: dict[int, np.ndarray] = {}        # world -> camera (registered cams only)
        self.t: dict[int, np.ndarray] = {}
        self.f: dict[int, float] = {}             # focal length (pixels), refined by BA
        self.pts = np.full((len(tracks), 3), np.nan)
        self.order: list[int] = []                # registration order

    def registered(self) -> list[int]:
        return list(self.R.keys())

    def center(self, c: int) -> np.ndarray:
        return -self.R[c].T @ self.t[c]

    def K(self, c: int) -> np.ndarray:
        cam = self.cams[c]
        return _K(self.f[c], cam["w"] / 2.0, cam["h"] / 2.0)

    def project(self, c: int, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project world points (N,3) -> (pixels (N,2), depth (N,))."""
        Xc = X @ self.R[c].T + self.t[c]
        z = Xc[:, 2:3]
        cam = self.cams[c]
        px = np.where(z > 0, Xc[:, 0:1] * self.f[c] / np.where(z > 0, z, 1.0) + cam["w"] / 2.0, np.inf)
        py = np.where(z > 0, Xc[:, 1:2] * self.f[c] / np.where(z > 0, z, 1.0) + cam["h"] / 2.0, np.inf)
        return np.hstack([px, py]), Xc[:, 2]

    def obs_pixel_error(self, X: np.ndarray, track_i: int) -> np.ndarray:
        """Per-observation reprojection error (px) of 3D point X in all registered cams of a track."""
        errs, cams_in = [], []
        for c, k in self.tracks[track_i]:
            if c in self.R:
                px, depth = self.project(c, X[None, :])
                if depth[0] <= 0:
                    return np.array([np.inf])
                errs.append(np.linalg.norm(px[0] - self.cams[c]["kp"][k]))
                cams_in.append(c)
        if not cams_in:
            return np.array([np.inf])
        return np.array(errs)


def _init_recon(cams: list[dict], pairs: dict, tracks: np.ndarray) -> _Recon:
    (i, j), (ii, jj, F) = max(pairs.items(), key=lambda kv: len(kv[1][0]))
    Ki = _K(cams[i]["f0"], cams[i]["w"] / 2.0, cams[i]["h"] / 2.0)
    Kj = _K(cams[j]["f0"], cams[j]["w"] / 2.0, cams[j]["h"] / 2.0)
    E = Kj.T @ F @ Ki
    p1 = _normalize(Ki, cams[i]["kp"][ii])
    p2 = _normalize(Kj, cams[j]["kp"][jj])
    _, R, t, _ = cv2.recoverPose(E.astype(np.float64), p1, p2, np.eye(3))
    t = t.ravel() / max(np.linalg.norm(t), 1e-12)
    rec = _Recon(cams, tracks)
    rec.R[i], rec.t[i], rec.f[i] = np.eye(3), np.zeros(3), cams[i]["f0"]
    rec.R[j], rec.t[j], rec.f[j] = R, t, cams[j]["f0"]
    rec.order = [i, j]
    return rec


def _normalize(K: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Pixel points (N,2) -> normalized camera coords (N,1,2) float64."""
    pts = np.hstack([pts, np.ones((len(pts), 1))]) @ np.linalg.inv(K).T
    return np.ascontiguousarray(pts[:, :2] / pts[:, 2:3]).reshape(-1, 1, 2)


def _triangulate_pair(rec: _Recon, a: int, ka: int, b: int, kb: int) -> np.ndarray | None:
    pa = rec.cams[a]["kp"][ka].reshape(-1, 1, 2).astype(np.float64)
    pb = rec.cams[b]["kp"][kb].reshape(-1, 1, 2).astype(np.float64)
    X = cv2.triangulatePoints(rec.K(a) @ _pose(rec, a), rec.K(b) @ _pose(rec, b), pa, pb)
    w = X[3, 0]
    if abs(w) < 1e-12:
        return None
    return (X[:3, 0] / w).ravel()


def _pose(rec: _Recon, c: int) -> np.ndarray:
    return np.hstack([rec.R[c], rec.t[c][:, None]])


def _triangulate_track(rec: _Recon, ti: int, obs_err_px: float, mean_err_px: float) -> np.ndarray | None:
    """Triangulate track ti from its widest-baseline registered pair; None if it fails checks."""
    obs = [(c, k) for c, k in rec.tracks[ti] if c in rec.R]
    if len(obs) < 2:
        return None
    centers = {c: rec.center(c) for c, _ in obs}
    best = max(((a, b) for a in obs for b in obs if a[0] != b[0]),
               key=lambda ab: np.linalg.norm(centers[ab[0][0]] - centers[ab[1][0]]))
    X = _triangulate_pair(rec, best[0][0], best[0][1], best[1][0], best[1][1])
    if X is None or not np.all(np.isfinite(X)):
        return None
    errs = rec.obs_pixel_error(X, ti)
    if len(errs) < 2 or errs.max() > obs_err_px or errs.mean() > mean_err_px:
        return None
    return X


def _triangulate_pending(rec: _Recon, obs_err_px: float, mean_err_px: float) -> None:
    reg = set(rec.R)
    for ti, track in enumerate(rec.tracks):
        if not np.isnan(rec.pts[ti, 0]) or sum(1 for c, _ in track if c in reg) < 2:
            continue
        X = _triangulate_track(rec, ti, obs_err_px, mean_err_px)
        if X is not None:
            rec.pts[ti] = X


def _register_loop(rec: _Recon, pairs: dict) -> None:
    """Greedily register cameras with RANSAC PnP until no more can be registered."""
    while True:
        reg = set(rec.R)
        cand = [c for c in range(rec.n) if c not in reg]
        if not cand:
            return
        corr: dict[int, list[tuple[int, int]]] = {}
        for c in cand:
            items = []
            for ti, track in enumerate(rec.tracks):
                if np.isnan(rec.pts[ti, 0]):
                    continue
                for cc, k in track:
                    if cc == c:
                        items.append((ti, k))
                        break
            if len(items) >= MIN_PNP_CORR:
                corr[c] = items
        if not corr:
            return
        c = max(corr, key=lambda c: len(corr[c]))
        tis = np.array([ti for ti, _ in corr[c]], np.int64)
        kps = np.array([k for _, k in corr[c]], np.int64)
        obj = np.ascontiguousarray(rec.pts[tis], np.float32)
        img = np.ascontiguousarray(rec.cams[c]["kp"][kps], np.float32).reshape(-1, 1, 2)
        K = _K(rec.cams[c]["f0"], rec.cams[c]["w"] / 2.0, rec.cams[c]["h"] / 2.0)  # prior K for PnP
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K, None, useExtrinsicGuess=False,
                                                iterationsCount=2000, reprojectionError=PNP_RANSAC_PX,
                                                confidence=0.9999, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inl is None or len(inl) < 6:
            return  # best-connected candidate failed: wider registration needs BA first
        inlier_mask = np.zeros(len(obj), bool)
        inlier_mask[np.asarray(inl).ravel()] = True  # inliers can be shorter than the input
        try:
            _, rvec, tvec = cv2.solvePnP(obj[inlier_mask], img[inlier_mask], K, None,
                                         rvec=rvec, tvec=tvec, useExtrinsicGuess=True,
                                         flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            pass
        R, _ = cv2.Rodrigues(rvec)
        rec.R[c], rec.t[c], rec.f[c] = R, np.asarray(tvec).ravel(), rec.cams[c]["f0"]
        rec.order.append(c)
        _triangulate_pending(rec, TRI_OBS_ERR_PX, TRI_MEAN_ERR_PX)


# --------------------------------------------------------------------------- bundle adjustment


def _bundle_adjust(rec: _Recon, max_points: int) -> None:
    """Sparse BA over camera focals + poses (first camera fixed) and triangulated points.

    Observations that are already grossly inconsistent at the current solution are dropped
    beforehand: with a robust loss a few far outliers dominate the optimality measure and the
    optimizer burns its whole budget chasing them."""
    reg = rec.order  # registration order; reg[0] is the gauge origin
    pos_of = {c: p for p, c in enumerate(reg)}
    valid = ~np.isnan(rec.pts[:, 0])
    ti_all = np.where(valid)[0]
    if len(ti_all) > max_points:  # deterministic subsample
        ti_all = np.sort(_RNG.choice(ti_all, max_points, replace=False))
    obs = [(c, ti, k) for ti in ti_all for c, k in rec.tracks[ti] if c in pos_of]
    if len(obs) < 8 * len(reg):
        return
    pt_idx = {ti: m for m, ti in enumerate(ti_all)}
    obs_cam = np.array([pos_of[o[0]] for o in obs], np.int64)
    obs_p = np.array([pt_idx[o[1]] for o in obs], np.int64)
    obs_uv = np.array([rec.cams[o[0]]["kp"][o[2]] for o in obs], np.float64)
    nc, M = len(reg), len(ti_all)
    f0s = np.array([rec.cams[c]["f0"] for c in reg])
    cxs = np.array([rec.cams[c]["w"] / 2.0 for c in reg])
    cys = np.array([rec.cams[c]["h"] / 2.0 for c in reg])
    pose_base, pts_base = nc, nc + 6 * (nc - 1)

    def unpack(x):
        fs = f0s * x[:nc]                                # focal ratio per camera
        poses = x[pose_base:pts_base].reshape(nc - 1, 6)
        pts = x[pts_base:].reshape(M, 3)
        return fs, poses, pts

    pose0 = []
    for c in reg[1:]:
        rv, _ = cv2.Rodrigues(rec.R[c])
        pose0 += [rv.ravel(), rec.t[c]]
    x0 = np.concatenate([
        np.array([rec.f[c] / rec.cams[c]["f0"] for c in reg]),
        np.concatenate(pose0) if pose0 else np.zeros(0),
        rec.pts[ti_all].ravel()])

    def residuals(x, cam_idx, p_idx, uv):
        fs, poses, pts = unpack(x)
        r = np.empty(2 * len(cam_idx))
        fixed_R, fixed_t = rec.R[reg[0]], rec.t[reg[0]]
        for p in range(nc):
            sel = np.where(cam_idx == p)[0]
            if len(sel) == 0:
                continue
            if p == 0:
                R, t = fixed_R, fixed_t
            else:
                R, _ = cv2.Rodrigues(poses[p - 1, :3])
                t = poses[p - 1, 3:]
            Xc = pts[p_idx[sel]] @ R.T + t
            z = np.where(np.abs(Xc[:, 2]) > 1e-9, Xc[:, 2], 1e-9)
            px = Xc[:, 0] * fs[p] / z + cxs[p]
            py = Xc[:, 1] * fs[p] / z + cys[p]
            r[2 * sel] = px - uv[sel, 0]
            r[2 * sel + 1] = py - uv[sel, 1]
        return r

    r0 = residuals(x0, obs_cam, obs_p, obs_uv)
    r0 = np.where(np.isfinite(r0), r0, 1e9)
    keep = (np.abs(r0).reshape(-1, 2) <= BA_OBS_MAX_PX).all(axis=1)
    if keep.sum() >= 8 * len(reg):  # drop gross outliers, unless that would starve BA
        obs_cam, obs_p, obs_uv = obs_cam[keep], obs_p[keep], obs_uv[keep]

    rows, cols = [], []
    for o in range(len(obs_cam)):
        r0x, p, m = 2 * o, int(obs_cam[o]), int(obs_p[o])
        for q in (0, 1):
            rows.append(r0x + q); cols.append(p)                       # focal
            if p > 0:
                for v in range(6):
                    rows.append(r0x + q); cols.append(pose_base + 6 * (p - 1) + v)
            for v in range(3):
                rows.append(r0x + q); cols.append(pts_base + 3 * m + v)
    S = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * len(obs_cam), len(x0))).tocsr()
    bounds_lo = np.full(len(x0), -np.inf); bounds_lo[:nc] = 0.25
    bounds_hi = np.full(len(x0), np.inf); bounds_hi[:nc] = 4.0
    res = least_squares(lambda x: residuals(x, obs_cam, obs_p, obs_uv), x0, jac_sparsity=S,
                        loss="huber", f_scale=2.0, method="trf", bounds=(bounds_lo, bounds_hi),
                        x_scale="jac", gtol=1e-6, max_nfev=120)
    fs, poses, pts = unpack(res.x)
    for p, c in enumerate(reg):
        rec.f[c] = fs[p]
        if p > 0:
            R, _ = cv2.Rodrigues(poses[p - 1, :3])
            u, _, vt = np.linalg.svd(R)
            rec.R[c] = u @ vt
            rec.t[c] = poses[p - 1, 3:]
    rec.pts[ti_all] = pts


# --------------------------------------------------------------------------- public entry


def _reconstruct(cams: list[dict], pairs: dict, tracks: np.ndarray) -> _Recon:
    """Initial pair + incremental registration for one focal scale (cams carry the scaled f0)."""
    rec = _init_recon(cams, pairs, tracks)
    _triangulate_pending(rec, TRI_OBS_ERR_PX, TRI_MEAN_ERR_PX)
    _register_loop(rec, pairs)
    return rec


def _fit_cost(rec: _Recon) -> float:
    """Median per-track reprojection error (px) over every track seen by >= 2 registered cameras.

    Unfiltered triangulation, so the measure does not depend on which tracks happened to pass
    the reconstruction-time filters; failed tracks count as large errors."""
    errs = []
    for ti in range(len(rec.tracks)):
        X = _triangulate_track(rec, ti, np.inf, np.inf)
        if X is None:
            errs.append(100.0)
            continue
        e = rec.obs_pixel_error(X, ti)
        errs.append(min(float(np.mean(np.minimum(e, 1e3))), 100.0))
    return float(np.median(errs)) if errs else np.inf


def _sweep_scale(cams: list[dict], pairs: dict, tracks: np.ndarray) -> tuple[float, _Recon]:
    """Pick the common focal scale with the best-fitting reconstruction (see FOCAL_SEEDS).

    Returns (scale, best probe reconstruction). The probe runs on a track subset; the caller
    rebuilds at the winning scale with all tracks."""
    sub = tracks
    if len(tracks) > SWEEP_TRACKS:
        sub = [tracks[i] for i in np.sort(_RNG.choice(len(tracks), SWEEP_TRACKS, replace=False))]

    def probe(scale: float) -> tuple[tuple, _Recon, float] | None:
        scaled = [dict(c, f0=c["f0"] * scale) for c in cams]
        try:
            rec = _reconstruct(scaled, pairs, sub)
        except (SfmError, cv2.error, ValueError):
            return None
        if len(rec.R) < 2:
            return None
        return (-len(rec.R), _fit_cost(rec)), rec, scale

    best: tuple | None = None
    for s in FOCAL_SEEDS:
        r = probe(s)
        if r and (best is None or r[0] < best[0]):
            best = r
    if best is None:
        raise SfmError("no focal seed produced a 2-camera reconstruction")
    for f in FOCAL_REFINE:
        r = probe(best[2] * f)
        if r and r[0] < best[0]:
            best = r
    return best[2], best[1]


def estimate_sfm(images: dict[str, np.ndarray]) -> PoseResult:
    ids = sorted(images)
    if len(ids) < 2:
        raise SfmError("pose estimation needs at least 2 images")
    cams = [_extract_features(i, images[i]) for i in ids]
    pairs = _match_pairs(cams)
    if not pairs:
        raise SfmError("no image pair could be geometrically verified; cannot estimate poses")
    tracks = _build_tracks(pairs, cams)
    if len(ids) >= 3:
        scale, _ = _sweep_scale(cams, pairs, tracks)
    else:  # 2 cameras: focal is degenerate, keep the prior
        scale = 1.0
    rec = _reconstruct([dict(c, f0=c["f0"] * scale) for c in cams], pairs, tracks)
    _bundle_adjust(rec, BA_SUB_POINTS)
    before = set(rec.R)
    _register_loop(rec, pairs)          # retry leftovers with refined geometry
    if len(rec.R) < 2:
        raise SfmError("fewer than 2 cameras could be registered")
    n_valid = int((~np.isnan(rec.pts[:, 0])).sum())
    if set(rec.R) != before or n_valid > BA_SUB_POINTS:
        _bundle_adjust(rec, BA_MAX_POINTS)  # new cameras or points need a final refinement

    poses, points, colors = {}, [], []
    for c in sorted(rec.R):
        cam = cams[c]
        poses[cam["id"]] = CameraPose(cam["id"], _K(rec.f[c], cam["w"] / 2.0, cam["h"] / 2.0),
                                     rec.R[c], rec.t[c], cam["w"], cam["h"])
    for ti, track in enumerate(rec.tracks):
        X = rec.pts[ti]
        if np.isnan(X[0]):
            continue
        errs = rec.obs_pixel_error(X, ti)
        if errs.max() > FINAL_OBS_ERR_PX or errs.mean() > FINAL_MEAN_ERR_PX:
            continue
        reg_obs = [(c, k) for c, k in track if c in rec.R]
        points.append(X)
        colors.append(np.mean([rec.cams[c]["colors"][k] for c, k in reg_obs], axis=0))
    if not points:
        raise SfmError("reconstruction produced no valid 3D points")
    return PoseResult(poses, np.array(points, np.float64), np.clip(np.array(colors), 0, 255).astype(np.uint8))
