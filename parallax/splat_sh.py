"""Spherical-harmonics eval in the INRIA 3DGS convention (world-space unit dirs).

Basis and constants match graphdeco gaussian-splatting `utils/sh_utils.py`
(PlenOctree eval_sh), degrees 0-4. Directions are world-space unit vectors
from the camera center to the gaussian mean (INRIA `forward.cuh`
`dir = p_orig - campos`, normalized). Coefficient layout is (N, K, 3) with
K = (degree + 1) ** 2: sh[:, 0] is the DC term, the remaining rows are the
f_rest_* coefficients of a standard INRIA .ply. Colors are unclamped, as in
INRIA; clip only when converting to uint8.

`eval_sh` works with both numpy and torch tensors (only shared ops are used).
"""
from __future__ import annotations

import numpy as np

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = [
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
]
C3 = [
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
]
C4 = [
    2.5033429417967046,
    -1.7701307697799304,
    0.9461746957575601,
    -0.6690465435572892,
    0.10578554691520431,
    -0.6690465435572892,
    0.47308734787878004,
    -1.7701307697799304,
    0.6258357354491761,
]


def num_sh_coeffs(degree: int) -> int:
    return (int(degree) + 1) ** 2


def sh_dc_to_rgb(dc) -> np.ndarray:
    """DC coefficients (N, 1, 3) (or (N, 3)) -> linear rgb in [0, 1] (approx)."""
    dc = np.asarray(dc, float).reshape(-1, 3)
    return np.clip(dc * C0 + 0.5, 0.0, 1.0)


def rgb_to_sh_dc(rgb) -> np.ndarray:
    """Linear rgb (N, 3) in [0, 1] -> DC coefficients (N, 1, 3)."""
    rgb = np.asarray(rgb, float).reshape(-1, 3)
    return ((rgb - 0.5) / C0).reshape(-1, 1, 3)


def eval_sh(deg: int, sh, dirs):
    """Evaluate degree-`deg` spherical harmonics. Works with numpy and torch.

    sh: (..., K, 3) coefficients, K >= (deg + 1) ** 2 (INRIA ply order).
    dirs: (..., 3) world-space unit vectors (camera center -> gaussian mean).
    Returns (..., 3) unclamped colors.
    """
    deg = int(deg)
    assert 0 <= deg <= 4
    K = num_sh_coeffs(deg)
    assert sh.shape[-2] >= K and sh.shape[-1] == 3, f"bad sh shape {tuple(sh.shape)} for deg {deg}"
    x, y, z = dirs[..., 0:1], dirs[..., 1:2], dirs[..., 2:3]
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, xz = x * y, y * z, x * z

    b = [C0]                                            # degree 0
    if deg >= 1:
        b += [-C1 * y, C1 * z, -C1 * x]
    if deg >= 2:
        b += [C2[0] * xy,
              C2[1] * yz,
              C2[2] * (2.0 * zz - xx - yy),
              C2[3] * xz,
              C2[4] * (xx - yy)]
    if deg >= 3:
        b += [C3[0] * y * (3.0 * xx - yy),
              C3[1] * xy * z,
              C3[2] * y * (4.0 * zz - xx - yy),
              C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
              C3[4] * x * (4.0 * zz - xx - yy),
              C3[5] * z * (xx - yy),
              C3[6] * x * (xx - 3.0 * yy)]
    if deg >= 4:
        b += [C4[0] * xy * (xx - yy),
              C4[1] * yz * (3.0 * xx - yy),
              C4[2] * xy * (7.0 * zz - 1.0),
              C4[3] * yz * (7.0 * zz - 3.0),
              C4[4] * (zz * (35.0 * zz - 30.0) + 3.0),
              C4[5] * xz * (7.0 * zz - 3.0),
              C4[6] * (xx - yy) * (7.0 * zz - 1.0),
              C4[7] * xz * (xx - 3.0 * yy),
              C4[8] * (xx * (xx - 3.0 * yy) - yy * (3.0 * xx - yy))]

    result = b[0] * sh[..., 0, :]
    for k in range(1, K):
        result = result + b[k] * sh[..., k, :]
    return result


def eval_sh_color(deg: int, sh, dirs):
    """Render-side color as INRIA/gsplat compute it: clamp_min(eval_sh(...) + 0.5, 0).

    The +0.5 is why the DC term of a color rgb is (rgb - 0.5) / C0 (RGB2SH). Only the
    negative side is clamped; values above 1 pass through unclamped, as in INRIA.
    """
    c = eval_sh(deg, sh, dirs) + 0.5
    return c.clamp_min(0.0) if hasattr(c, "clamp_min") else np.maximum(c, 0.0)


def ply_f_rest_fields(degree: int) -> list[str]:
    """f_rest_* property names of a standard INRIA .ply for `degree` (0 -> [])."""
    names = []
    for k in range(1, num_sh_coeffs(int(degree))):
        for c in range(3):
            names.append(f"f_rest_{(k - 1) * 3 + c}")
    return names


def sh_to_ply_order(sh: np.ndarray) -> np.ndarray:
    """(N, K, 3) coefficients -> flat (N, 3 * K) in ply f_rest order (k-major, rgb per k)."""
    sh = np.asarray(sh, np.float32)
    return sh.reshape(len(sh), -1)


def ply_order_to_sh(flat: np.ndarray) -> tuple[np.ndarray, int]:
    """Flat ply f_dc/f_rest columns (N, 3 * K) -> ((N, K, 3) coefficients, degree)."""
    flat = np.asarray(flat, np.float32)
    K = flat.shape[1] // 3
    degree = round(K ** 0.5) - 1
    assert num_sh_coeffs(degree) == K, f"nonstandard sh count {K}"
    return flat.reshape(len(flat), K, 3), degree
