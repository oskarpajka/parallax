"""Standard 3D Gaussian Splatting PLY I/O (INRIA layout, SH degree 0-3).
Fields: x y z nx ny nz f_dc_0..2 [f_rest_0..44] opacity(logit) scale_0..2(log) rot_0..3(wxyz).
f_rest_* (k-major: coefficient index outer, then channel) are written when the caller
supplies SH coefficients; readers that only need an approximate color use f_dc_0..2.
"""
import numpy as np
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


def write_splat_ply(path, xyz, rgb01, opacity01, scales, rots, sh=None):
    """Write a standard INRIA 3DGS ply. sh: optional (N, K, 3) raw SH coefficients with
    K = (degree+1)**2 (parallax.splat_sh): sh[:, 0] is written as f_dc_0..2 (rgb01 is
    then only a fallback when sh is None) and sh[:, 1:] as f_rest_*."""
    from parallax.splat_sh import sh_to_ply_order
    n = len(xyz)
    names = ["x", "y", "z", "nx", "ny", "nz"]
    if sh is not None:
        flat = sh_to_ply_order(np.asarray(sh, np.float32))          # (N, 3*K)
        dc = flat[:, 0:3]
        rest = flat[:, 3:]
        names += ["f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(rest.shape[1])]
    else:
        dc = (np.asarray(rgb01) - 0.5) / SH_C0
        rest = None
        names += ["f_dc_0", "f_dc_1", "f_dc_2"]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    a = np.zeros(n, dtype=[(k, "f4") for k in names])
    a["x"], a["y"], a["z"] = np.asarray(xyz).T
    a["f_dc_0"], a["f_dc_1"], a["f_dc_2"] = dc.T
    if rest is not None:
        for i in range(rest.shape[1]):
            a[f"f_rest_{i}"] = rest[:, i]
    o = np.clip(opacity01, 1e-4, 1 - 1e-4)
    a["opacity"] = np.log(o / (1 - o))
    a["scale_0"], a["scale_1"], a["scale_2"] = np.log(np.asarray(scales)).T
    r = np.asarray(rots, float)
    r = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
    a["rot_0"], a["rot_1"], a["rot_2"], a["rot_3"] = r.T
    PlyData([PlyElement.describe(a, "vertex")]).write(str(path))


def read_splat_ply(path):
    """Read an INRIA 3DGS ply. Returns dict(xyz, rgb, opacity, scales, rots[, sh, sh_degree]).
    rgb is the SH DC term mapped to [0, 1] (fine when viewed from any direction);
    "sh" (N, K, 3) and "sh_degree" are present when the file carries f_rest_* fields."""
    from parallax.splat_sh import ply_order_to_sh
    v = PlyData.read(str(path))["vertex"]
    fields = list(v.data.dtype.names or [])
    xyz = np.stack([v["x"], v["y"], v["z"]], 1)
    rgb = np.clip(np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1) * SH_C0 + 0.5, 0, 1)
    op = 1 / (1 + np.exp(-np.asarray(v["opacity"])))
    sc = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1))
    rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1)
    g = dict(xyz=xyz, rgb=rgb, opacity=op, scales=sc, rots=rot)
    n_rest = sum(1 for f in fields if f.startswith("f_rest_"))
    if n_rest:
        cols = ["f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(n_rest)]
        if all(c in fields for c in cols):
            flat = np.stack([np.asarray(v[c], np.float32) for c in cols], 1)
            sh, degree = ply_order_to_sh(flat)
            g["sh"], g["sh_degree"] = sh, degree
    return g
