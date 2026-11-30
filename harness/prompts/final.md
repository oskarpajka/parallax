You are running the FINAL reconstruction of "parallax" on the #1 place: **{{place}}**.
Place config with its public cameras (urls, positions, terms notes, verifier notes): {{cfg}}
Read AGENTS.md and README.md first.

Steps:
1. Use `python -m parallax.pipeline` (fix bugs you hit, keep tests green) to grab ~10-20 min of frames
   per working camera (respect source terms; low frame rate is fine), sync, extract static backgrounds,
   blur faces and plates, estimate poses (VGGT/MASt3R on Modal, COLMAP fallback), train Gaussian splats.
2. GPU via `pmodal --gpu A10G --minutes 40 -- <cmd>` (A100 only if A10G is not enough). Total Modal budget
   for you is limited; check pmodal's printed spend; prefer A10G.
3. Save the result in results/{{slug}}/: scene.json, compressed splat (<= 40 MB), blurred static
   backgrounds, camera poses, and the viewer bundle so `python -m http.server` + viewer/index.html?scene=
   ../results/{{slug}}/scene.json shows the orbitable place with toggleable cameras and live frames projected.
   NEVER save unblurred frames. Add results/{{slug}}/README.md with sources, attributions, terms notes and
   quality notes.
4. Commit everything (git add -A; commit). Do NOT push. End with a summary of quality and what is missing.

Also honor the 'Performance & platforms' section of AGENTS.md (Windows/macOS/Linux, fast on NVIDIA RTX via a local CUDA backend, WebGPU viewer with WebGL2 fallback).
