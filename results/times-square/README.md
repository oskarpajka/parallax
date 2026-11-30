
## Round 2 (re-run)
10 cameras (selected by overlap), VGGT poses on Modal, gsplat-based trainer on Modal A10G: 150k gaussians,
7k iterations at 320 px. Denser and closer to the real street layout than round 1, but still streaky
(few, wide-baseline views at low resolution). Known bug: `--splat-backend auto` falls back to the slow CPU
trainer when run through pmodal; pass `--splat-backend modal` (or `local` on a CUDA PC).
