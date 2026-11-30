# parallax

Reconstruct real places on Earth in 3D from multiple public webcams viewing the same spot, with live feeds
projected into the 3D scene.

- `harness/` — swarm orchestrator (Mistral Vibe agents), camera probe, place ranking, budget ledger.
- `parallax/` — pipeline modules: grabber, sync, background, pose, splat, blur, projection, pipeline.
- `viewer/` — three.js viewer (see viewer/README.md).
- `results/<place>/` — final reconstructions (branch `result/<place>`).

Status: `python harness/status.py`. Kill switch: `touch STOP`.
