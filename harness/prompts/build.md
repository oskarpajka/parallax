You are one of {{n}} competing engineers (#{{idx}}) building the **{{module}}** module of "parallax"
(3D reconstruction of real places from multiple public webcams + live frames projected into the 3D scene).
You work in this git worktree on your own branch. Read AGENTS.md, README.md, parallax/types.py and the
interface stub for your module, then the tests in {{tests}}.

Goal: implement the module so that `python -m pytest -q {{tests}}` passes, with real, robust code
(no special-casing the test data). Quality, speed and clarity matter: 2 reviewers will compare your
branch with the other candidates.

Rules:
- DO NOT modify anything under tests/, pytest.ini or conftest.py (that disqualifies you). Only touch files
  for your module (+ requirements.txt if you truly need a package; `pip install` it).
- GPU work goes to Modal only via `pmodal -- <command>` (T4 only, small per-job budget, read GPU type from
  env PARALLAX_GPU). Tests marked `modal` run with: `pmodal -- python -m pytest -q -m modal {{tests}}`.
  Keep Modal functions short (timeout <= 600 s). Never call `modal deploy`.
- Privacy: no face/person identification or tracking.
- Commit often with `git add -A && git commit -m ...`. Do NOT push. Finish with all work committed and a
  short summary of your design in your last message.

Also honor the 'Performance & platforms' section of AGENTS.md (Windows/macOS/Linux, fast on NVIDIA RTX via a local CUDA backend, WebGPU viewer with WebGL2 fallback).
