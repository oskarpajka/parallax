import numpy as np
from parallax.projection import blend_weights, colorize_points, project_points, projector_uniforms
from synth import cameras, render, scene_points


def test_project_points_matches_K():
    c = cameras(1, 320, 240)[0]
    P = np.array([c.center + 5 * c.R[2], c.center - 5 * c.R[2], c.center + 5 * c.R[2] + 50 * c.R[0]])
    uv, z, vis = project_points(P, c)
    assert np.allclose(uv[0], [160, 120], atol=1e-6) and abs(z[0] - 5) < 1e-9
    assert vis.tolist() == [True, False, False]


def test_colorize_with_occlusion():
    c = cameras(1, 320, 240)[0]
    img, depth = render(c, depth=True)
    pts = scene_points(3000)
    col, m = colorize_points(pts, img, c, depth_map=depth)
    uv, z, vis = project_points(pts, c)
    assert m.sum() > 300 and not (m & ~vis).any()
    i = np.flatnonzero(m)[:50]
    px = np.clip(np.floor(uv[i]).astype(int), 0, [319, 239])
    assert np.abs(col[i].astype(int) - img[px[:, 1], px[:, 0]]).mean() < 20
    hidden = c.center + 0.5 * (pts[i[0]] - c.center)  # move a visible point's ray: a point BEHIND the surface
    behind = c.center + 1.5 * (pts[i[0]] - c.center)
    _, m2 = colorize_points(np.array([behind]), img, c, depth_map=depth)
    assert not m2[0]


def test_projector_uniforms_match_opencv():
    c = cameras(1, 320, 240)[0]
    U = projector_uniforms(c)
    V = np.array(U["viewMatrix"]).reshape(4, 4).T; Pm = np.array(U["projectionMatrix"]).reshape(4, 4).T
    pts = scene_points(500)
    uv, z, vis = project_points(pts, c)
    h = (Pm @ V @ np.c_[pts, np.ones(len(pts))].T).T
    ndc = h[:, :3] / h[:, 3:]
    px = np.c_[(ndc[:, 0] + 1) / 2 * 320, (1 - ndc[:, 1]) / 2 * 240]
    assert np.allclose(px[vis], uv[vis], atol=1e-3)
    assert np.all(np.abs(ndc[vis, 2]) <= 1)


def test_blend_weights():
    cams = cameras(3, 160, 120)
    pts = scene_points(500)
    w = blend_weights(pts, None, cams)
    assert w.shape == (500, 3) and (w >= 0).all()
    s = w.sum(1)
    assert np.allclose(s[s > 0], 1) and (s > 0).mean() > 0.3
