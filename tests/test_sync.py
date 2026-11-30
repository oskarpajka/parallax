import numpy as np
from parallax.sync import align, estimate_clock_offsets
from parallax.types import Frame

IMG = np.zeros((8, 8, 3), np.uint8)


def _frames(cam, ts):
    return [Frame(cam, float(t), IMG) for t in ts]


def test_align_basic():
    r = np.random.default_rng(0)
    fb = {c: _frames(c, np.arange(0, 20, 1.0) + off + r.uniform(-0.1, 0.1, 20))
          for c, off in (("a", 0), ("b", 0.2), ("c", -0.15))}
    groups = align(fb, tolerance_s=0.5)
    assert len(groups) >= 18
    used = set()
    for g in groups:
        assert len(g) >= 2
        ts = [f.t for f in g.values()]
        med = float(np.median(ts))
        assert all(abs(t - med) <= 0.5 + 1e-9 for t in ts)
        for f in g.values():
            assert id(f) not in used; used.add(id(f))
    mids = [np.median([f.t for f in g.values()]) for g in groups]
    assert mids == sorted(mids)


def test_align_different_rates_and_gaps():
    fb = {"fast": _frames("fast", np.arange(0, 10, 0.2)), "slow": _frames("slow", np.arange(0, 10, 2.0)),
          "gap": _frames("gap", [0.05, 8.0])}
    groups = align(fb, tolerance_s=0.3)
    assert 4 <= len(groups) <= 6
    assert sum("gap" in g for g in groups) == 2
    assert all(abs(g["fast"].t - g["slow"].t) <= 0.6 for g in groups if "slow" in g and "fast" in g)


def test_clock_offsets():
    r = np.random.default_rng(1)
    t = np.arange(0, 60, 0.5)
    flashes = [10.0, 23.0, 41.0]
    def cam(cid, delay):
        out = []
        for ti in t:
            v = 60 + r.integers(-3, 3)
            if any(0 <= ti - (f + delay) < 1.0 for f in flashes):
                v = 220
            out.append(Frame(cid, float(ti), np.full((8, 8, 3), v, np.uint8)))
        return out
    off = estimate_clock_offsets({"a": cam("a", 0), "b": cam("b", 2.0), "c": cam("c", -1.5)})
    assert off["a"] == 0.0
    assert abs(off["b"] - 2.0) <= 0.5 and abs(off["c"] + 1.5) <= 0.5
