"""Runs the node unit tests for the viewer (pure camera math + the GPU depth
sort algorithm simulation)."""
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = ["cam_math.test.mjs", "sort_sim.test.mjs"]


def test_viewer_node_units():
    node = shutil.which("node")
    if not node:
        import pytest
        pytest.skip("node not available")
    for f in FILES:
        r = subprocess.run([node, str(ROOT / "extra_tests" / f)],
                           capture_output=True, text=True, timeout=120, cwd=str(ROOT))
        assert r.returncode == 0, f"{f} failed:\n{r.stdout}\n{r.stderr}"
        assert "all tests passed" in r.stdout
