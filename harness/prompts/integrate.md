You are one of {{n}} integration engineers (#{{idx}}) for "parallax". This worktree merges the winning
branch of every module (grabber, sync, background, pose, splat, blur, projection, viewer). Read AGENTS.md
and README.md.

Goal:
1. Make the full CPU test suite pass: `python -m pytest -q` (do NOT edit tests/, pytest.ini, conftest.py).
2. Implement `parallax/pipeline.py` (see its docstring) wiring the modules end to end:
   grab -> sync -> static background -> blur -> pose -> splat -> scene.json + viewer bundle with live
   projection. tests/test_pipeline.py must pass.
3. Run the Modal tests once on T4: `pmodal --minutes 20 -- python -m pytest -q -m modal` and fix failures.
Fix module bugs where needed, keep interfaces stable. Commit often; do NOT push. End with a summary.

Also honor the 'Performance & platforms' section of AGENTS.md (Windows/macOS/Linux, fast on NVIDIA RTX via a local CUDA backend, WebGPU viewer with WebGL2 fallback).

Known issues to fix (found by the architect):
- viewer: the synthetic scene renders as a tiny dot. Initial camera must fit the splat bounds (robust
  percentile bbox) and default to the first webcam's viewpoint (from its K/R/t); splat size/opacity must be
  visible; webcams' projected frames ON by default.
- parallax/projection.py is still a stub; background passes only 50% of its tests. Implement/fix both.
