import numpy as np, pytest
from parallax.pose import estimate_poses
from synth import cameras, render


def _rot_err(Ra, Rb):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def _check(res, gt, rot_tol, dir_tol):
    assert len(res.poses) >= 3
    ids = sorted(res.poses)
    for i in ids:
        p = res.poses[i]
        assert p.K.shape == (3, 3) and p.R.shape == (3, 3) and p.t.shape == (3,)
        assert abs(np.linalg.det(p.R) - 1) < 1e-3
    for a in ids:
        for b in ids:
            if a >= b:
                continue
            ga, gb, ea, eb = gt[a], gt[b], res.poses[a], res.poses[b]
            assert _rot_err(gb.R @ ga.R.T, eb.R @ ea.R.T) < rot_tol, (a, b)
            dg = ga.R @ (gb.center - ga.center); de = ea.R @ (eb.center - ea.center)
            ang = np.degrees(np.arccos(np.clip(dg @ de / np.linalg.norm(dg) / np.linalg.norm(de), -1, 1)))
            assert ang < dir_tol, (a, b, ang)
    assert res.points.ndim == 2 and res.points.shape[1] == 3 and len(res.points) >= 100
    assert res.colors.shape == res.points.shape and res.colors.dtype == np.uint8


@pytest.fixture(scope="module")
def scene():
    cams = cameras(5, 480, 360)
    return {c.cam_id: render(c) for c in cams}, {c.cam_id: c for c in cams}


def test_cpu_backend(scene):
    imgs, gt = scene
    _check(estimate_poses(imgs, backend="cpu"), gt, rot_tol=3.0, dir_tol=10.0)


def test_mixed_resolution_cpu(scene):
    import cv2
    imgs, gt = scene
    imgs = dict(imgs); imgs["cam1"] = cv2.resize(imgs["cam1"], (720, 540))
    res = estimate_poses(imgs, backend="cpu")
    assert res.poses["cam1"].width == 720 if "cam1" in res.poses else True
    assert len(res.poses) >= 3


@pytest.mark.modal
def test_modal_backend(scene):
    imgs, gt = scene
    _check(estimate_poses(imgs, backend="modal"), gt, rot_tol=5.0, dir_tol=15.0)
