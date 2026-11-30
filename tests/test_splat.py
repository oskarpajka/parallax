import numpy as np, pytest
from parallax.splat import render_splats, train_splats
from parallax.splat_io import read_splat_ply
from synth import cameras, render, scene_points


def psnr(a, b):
    m = np.mean((a.astype(float) - b) ** 2)
    return 10 * np.log10(255 ** 2 / max(m, 1e-9))


@pytest.fixture(scope="module")
def data():
    cams = cameras(5, 160, 120)
    imgs = {c.cam_id: render(c) for c in cams}
    pts = scene_points(8000)
    return cams, imgs, pts


def _colors(pts, cams, imgs):
    from parallax.types import CameraPose
    c = cams[2]; uvw = (c.K @ (c.R @ pts.T + c.t[:, None])).T
    uv = np.clip((uvw[:, :2] / uvw[:, 2:]).astype(int), 0, [c.width - 1, c.height - 1])
    return imgs[c.cam_id][uv[:, 1], uv[:, 0]]


def test_cpu_train_and_render(tmp_path, data):
    cams, imgs, pts = data
    train = {c.cam_id: c for c in cams if c.cam_id != "cam2"}
    out = train_splats({k: imgs[k] for k in train}, train, pts, _colors(pts, cams, imgs), str(tmp_path / "s.ply"),
                       iters=100, backend="cpu", max_gaussians=20000)
    g = read_splat_ply(out)
    assert 1000 <= len(g["xyz"]) <= 20000
    inside = np.all((g["xyz"] > [-3.6, -0.6, -3.6]) & (g["xyz"] < [3.6, 3.6, 3.6]), 1).mean()
    assert inside > 0.8
    r = render_splats(out, cams[2], backend="cpu")
    assert r.shape == (120, 160, 3) and r.dtype == np.uint8
    assert psnr(r, imgs["cam2"]) > 12


@pytest.mark.modal
def test_modal_quality(tmp_path, data):
    cams, imgs, pts = data
    big = cameras(6, 320, 240)
    imgs = {c.cam_id: render(c) for c in big}
    train = {c.cam_id: c for c in big if c.cam_id != "cam3"}
    out = train_splats({k: imgs[k] for k in train}, train, pts, _colors(pts, big[:3] * 2, {**imgs}),
                       str(tmp_path / "m.ply"), iters=3000, backend="modal")
    assert psnr(render_splats(out, big[3], backend="cpu"), imgs["cam3"]) > 18
