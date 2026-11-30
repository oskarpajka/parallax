# parallax — rules for all agents

Project: reconstruct real places in 3D from several PUBLIC webcams looking at the same spot from different
angles; project live frames into the 3D scene; show it in a three.js viewer.

Layout: `parallax/` python package (one module per stage, interfaces fixed in the stub docstrings),
`parallax/types.py` shared types + conventions, `parallax/splat_io.py` 3DGS PLY I/O, `viewer/` web viewer
(contract in viewer/README.md), `tests/` (read-only for agents), `tests/synth.py` synthetic ground truth.

Hard rules
- Never edit tests/, pytest.ini, conftest.py. Never push. Never commit to main. Commit on your branch.
- GPU only through `pmodal [--gpu T4] [--minutes N] -- <cmd>`; code reads the GPU type from env PARALLAX_GPU.
  Modal functions: timeout <= 600 s for tests, use `modal.App(...)` + `app.run()` from python (no deploy).
  Cache model weights in a `modal.Volume` named `parallax-weights`.
- Privacy: only intentionally public cameras; never unsecured/private cameras. No face/person identification
  or tracking. Blur faces and plates in anything saved to disk or git. Respect each source's terms.
- Don't commit big binaries except final results (<= 50 MB per file). No secrets in files.
- Python 3.13; shared deps in requirements.txt are already installed. Images are RGB uint8.
- Run CPU tests: `python -m pytest -q tests/test_<module>.py`.

Performance & platforms (owner requirement)
- Must run exceptionally well on Windows, macOS and Linux, and be fast on NVIDIA RTX GPUs (owner has one).
- Python: pose/splat/blur get a `backend="local"` that uses CUDA (torch/gsplat) when `torch.cuda.is_available()`,
  then Apple MPS, then CPU; `auto` = local CUDA if present, else Modal, else CPU. No Linux-only assumptions
  (use pathlib, no shell-isms, ffmpeg via imageio-ffmpeg if not on PATH).
- Viewer: WebGPU renderer when available with WebGL2 fallback; GPU radix/depth sort in a worker; 60 fps at
  1080p on RTX-class GPUs with ~1M splats, graceful LOD on laptops/phones; works in Chrome, Edge, Firefox, Safari.
