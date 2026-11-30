import cv2, numpy as np, pytest
from skimage import data
from parallax.blur import SUPPORTED_LABELS, blur_regions, blur_sensitive, detect_sensitive


def _sharp(a):
    return cv2.Laplacian(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()


def test_blur_regions_irreversible():
    img = (np.random.default_rng(0).random((200, 300, 3)) * 255).astype(np.uint8)
    out = blur_regions(img, [[50, 40, 150, 140]])
    assert out.shape == img.shape and out is not img
    assert _sharp(out[45:135, 55:145]) < 0.1 * _sharp(img[45:135, 55:145])
    assert np.array_equal(out[170:, :], img[170:, :])
    assert np.array_equal(img, (np.random.default_rng(0).random((200, 300, 3)) * 255).astype(np.uint8))


def test_labels():
    assert set(SUPPORTED_LABELS) == {"face", "plate"}


@pytest.mark.parametrize("backend", ["cpu", pytest.param("modal", marks=pytest.mark.modal)])
def test_face_detected_and_blurred(backend):
    img = data.astronaut()                     # 512x512, one face near x 160-260, y 40-160
    out, dets = blur_sensitive(img, backend=backend)
    faces = [d for d in dets if d["label"] == "face"]
    assert faces
    x0, y0, x1, y1 = faces[0]["box"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    assert 120 <= cx <= 300 and 20 <= cy <= 200
    assert _sharp(out[int(y0):int(y1), int(x0):int(x1)]) < 0.3 * _sharp(img[int(y0):int(y1), int(x0):int(x1)])


def test_small_faces_in_crowd_like_scene():
    face = data.astronaut()[30:180, 140:280]
    canvas = np.full((720, 1280, 3), 90, np.uint8)
    pos = [(100, 100), (500, 300), (900, 450)]
    for (x, y) in pos:
        canvas[y:y + 75, x:x + 70] = cv2.resize(face, (70, 75))
    dets = [d for d in detect_sensitive(canvas, backend="cpu") if d["label"] == "face"]
    hit = sum(any(d["box"][0] <= x + 35 <= d["box"][2] and d["box"][1] <= y + 37 <= d["box"][3] for d in dets)
              for x, y in pos)
    assert hit >= 2
