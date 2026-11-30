"""CPU tests for parallax/splat_sh (INRIA SH basis) and the f_rest ply roundtrip."""
import numpy as np
import pytest
from plyfile import PlyData

from parallax.splat_io import read_splat_ply, write_splat_ply
from parallax.splat_np import rasterize
from parallax.splat_sh import C0, eval_sh, eval_sh_color, num_sh_coeffs, ply_f_rest_fields
from synth import cameras, render, scene_points


def test_dc_roundtrip():
    rng = np.random.default_rng(0)
    rgb = rng.random((50, 3))
    sh = np.zeros((50, 16, 3), np.float32)
    sh[:, 0] = (rgb - 0.5) / C0
    out = eval_sh_color(0, sh, rng.random((50, 3)) - 0.5)
    assert np.allclose(out, rgb, atol=1e-5)


def test_degree_ramp_matches_full_eval():
    """Evaluating degree d must equal evaluating degree 3 with zeroed higher coefficients."""
    rng = np.random.default_rng(1)
    dirs = rng.normal(size=(40, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    sh = rng.normal(size=(40, 16, 3)).astype(np.float32) * 0.1
    full = eval_sh(3, sh, dirs)
    for deg in (1, 2):
        sh_low = sh.copy()
        sh_low[:, num_sh_coeffs(deg):] = 0.0
        assert np.allclose(eval_sh(3, sh_low, dirs), eval_sh(deg, sh, dirs), atol=1e-5)
    assert not np.allclose(full, eval_sh(2, sh, dirs), atol=1e-4)  # degree 3 really differs


def test_torch_numpy_same_eval():
    import torch
    rng = np.random.default_rng(2)
    dirs = rng.normal(size=(20, 3)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    sh = rng.normal(size=(20, 16, 3)).astype(np.float32)
    a = eval_sh(3, sh, dirs)
    b = eval_sh(3, torch.as_tensor(sh), torch.as_tensor(dirs)).numpy()
    assert np.allclose(a, b, atol=1e-4)


def test_ply_roundtrip_with_sh(tmp_path):
    rng = np.random.default_rng(3)
    n = 25
    xyz = rng.normal(size=(n, 3))
    rgb = rng.random((n, 3))
    opa = rng.random(n) * 0.8 + 0.1
    sc = rng.random((n, 3)) * 0.1 + 0.01
    rots = rng.normal(size=(n, 4))
    sh = rng.normal(size=(n, 16, 3)).astype(np.float32) * 0.2

    p = tmp_path / "s.ply"
    write_splat_ply(str(p), xyz, rgb, opa, sc, rots, sh=sh)
    names = set(PlyData.read(str(p))["vertex"].data.dtype.names)
    assert "f_rest_44" in names and "f_rest_0" in names
    assert len(ply_f_rest_fields(3)) == 45

    g = read_splat_ply(str(p))
    assert g["sh_degree"] == 3 and g["sh"].shape == (n, 16, 3)
    assert np.allclose(g["sh"], sh, atol=1e-5)
    assert np.allclose(g["rgb"], np.clip(sh[:, 0] * C0 + 0.5, 0, 1), atol=1e-4)
    # degree-0 file (no sh): same layout as before the upgrade
    p2 = tmp_path / "s0.ply"
    write_splat_ply(str(p2), xyz, rgb, opa, sc, rots)
    g0 = read_splat_ply(str(p2))
    assert "sh" not in g0 and np.allclose(g0["rgb"], rgb, atol=1e-4)


def test_numpy_rasterize_uses_sh(tmp_path):
    """shN=0 must render like plain rgb; nonzero sh must change the render."""
    cams = cameras(3, 64, 48)
    pts = scene_points(500)
    img = render(cams[0])
    u = np.array([[20.0, 24.0]])                       # one pixel of cam0, project back
    # project pts to cam0 and take colors, as the tests do
    c = cams[0]
    uvw = (c.K @ (c.R @ pts.T + c.t[:, None])).T
    uv = np.clip((uvw[:, :2] / uvw[:, 2:]).astype(int), 0, [c.width - 1, c.height - 1])
    col = img[uv[:, 1], uv[:, 0]] / 255.0
    pose = c
    base, _ = rasterize(pts, col, np.full(len(pts), 0.9), np.full((len(pts), 3), 0.05),
                        np.tile([1.0, 0, 0, 0], (len(pts), 1)), pose, (0, 0, 0))
    sh0 = ((col - 0.5) / C0).astype(np.float32).reshape(len(pts), 1, 3)
    sh = np.concatenate([sh0, np.zeros((len(pts), 15, 3), np.float32)], axis=1)
    same, _ = rasterize(pts, col, np.full(len(pts), 0.9), np.full((len(pts), 3), 0.05),
                        np.tile([1.0, 0, 0, 0], (len(pts), 1)), pose, (0, 0, 0), sh=sh)
    assert np.allclose(base, same, atol=2e-2)
    sh[:, 1] = 0.8                                     # degree-1 view dependence
    diff, _ = rasterize(pts, col, np.full(len(pts), 0.9), np.full((len(pts), 3), 0.05),
                       np.tile([1.0, 0, 0, 0], (len(pts), 1)), pose, (0, 0, 0), sh=sh)
    assert np.abs(diff - base).max() > 1e-3


@pytest.mark.parametrize("deg", [1, 2, 3])
def test_sh_direction_dependence(deg):
    """Same coefficients, opposite directions -> different colors for deg >= 1."""
    rng = np.random.default_rng(4)
    sh = rng.normal(size=(10, num_sh_coeffs(deg), 3)).astype(np.float32)
    d = rng.normal(size=(10, 3)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    a = eval_sh(deg, sh, d)
    b = eval_sh(deg, sh, -d)
    assert np.abs(a - b).max() > 1e-3
