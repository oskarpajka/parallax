"""Standard 3D Gaussian Splatting PLY I/O (INRIA layout, SH degree 0 is enough).
Fields: x y z nx ny nz f_dc_0..2 [f_rest_*] opacity(logit) scale_0..2(log) rot_0..3(wxyz)."""
import numpy as np
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


def write_splat_ply(path, xyz, rgb01, opacity01, scales, rots):
    n = len(xyz)
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
             "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    a = np.zeros(n, dtype=[(k, "f4") for k in names])
    a["x"], a["y"], a["z"] = xyz.T
    dc = (np.asarray(rgb01) - 0.5) / SH_C0
    a["f_dc_0"], a["f_dc_1"], a["f_dc_2"] = dc.T
    o = np.clip(opacity01, 1e-4, 1 - 1e-4)
    a["opacity"] = np.log(o / (1 - o))
    a["scale_0"], a["scale_1"], a["scale_2"] = np.log(np.asarray(scales)).T
    r = np.asarray(rots, float); r = r / np.linalg.norm(r, axis=1, keepdims=True)
    a["rot_0"], a["rot_1"], a["rot_2"], a["rot_3"] = r.T
    PlyData([PlyElement.describe(a, "vertex")]).write(str(path))


def read_splat_ply(path):
    v = PlyData.read(str(path))["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1)
    rgb = np.clip(np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1) * SH_C0 + 0.5, 0, 1)
    op = 1 / (1 + np.exp(-np.asarray(v["opacity"])))
    sc = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1))
    rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1)
    return dict(xyz=xyz, rgb=rgb, opacity=op, scales=sc, rots=rot)
