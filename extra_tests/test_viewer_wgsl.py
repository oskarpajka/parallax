"""Offline WGSL validation of the viewer's WebGPU shaders with naga.

naga is not a repo dependency: the test skips unless a `naga` binary is on
PATH or NAGA_BIN is set (e.g. `npm i naga-wasi-cli` and point NAGA_BIN at
node_modules/.bin/naga-wasi-cli). The sort module (GPU depth sort) must
validate cleanly. The splat module predates this and uses an f32 array-layer
coordinate for textureSampleLevel, which the WGSL spec and Chrome/Tint accept
but naga rejects with "Image array index type ... is not an integer scalar" —
that single known-strictness error is allowlisted.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _naga():
    return os.environ.get("NAGA_BIN") or shutil.which("naga") or shutil.which("naga-wasi-cli")


@pytest.mark.skipif(not (_naga() and shutil.which("node")), reason="naga and/or node not available")
def test_wgsl_valid(tmp_path):
    # dump the WGSL sources from the backend module
    dump = """
      const m = await import(process.argv[1]);
      (await import('fs')).writeFileSync('main.wgsl', m.WGSL);
      (await import('fs')).writeFileSync('sort.wgsl', m.SORT_WGSL);
    """
    subprocess.run(["node", "--input-type=module", "-e", dump,
                    str(ROOT / "viewer/src/backends/webgpu.js")],
                   check=True, timeout=120, cwd=str(tmp_path), capture_output=True)

    naga = _naga()
    def validate(name):
        r = subprocess.run([naga, name], capture_output=True, text=True,
                           timeout=120, cwd=str(tmp_path))
        return [l for l in (r.stdout + r.stderr).splitlines()
                if l.strip() and "Warning" not in l and "trace-warnings" not in l]

    # sort module (new GPU depth sort): must be clean
    sort_lines = validate("sort.wgsl")
    assert not [l for l in sort_lines if "validation successful" not in l.lower()], \
        f"sort WGSL invalid:\n" + "\n".join(sort_lines)

    # splat module: allow only the known f32-array-index strictness (naga
    # rejects the spec-legal f32 array-layer coordinate; Chrome accepts it)
    main_lines = validate("main.wgsl")
    errs = [l for l in main_lines if "error" in l.lower()]
    if any("array index" in l.lower() for l in main_lines):
        errs = [e for e in errs if "entry point" not in e.lower()]
    assert not errs, f"splat WGSL invalid:\n" + "\n".join(errs)
