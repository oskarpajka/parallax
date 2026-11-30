"""End-to-end pipeline (written in the integration phase).

python -m parallax.pipeline --place place.json --out results/<slug> [--minutes 10] [--synthetic]
  place.json: {"name": ..., "cams": [{"id"|"name", "url", ...}]}
Steps: grab -> sync -> background -> blur -> pose -> splat -> scene.json (viewer contract, see viewer/README.md)
"""


def run(place: dict, out_dir: str, minutes: float = 10, pose_backend: str = "auto",
        splat_backend: str = "auto", blur_backend: str = "auto", frames_per_cam: int = 30) -> str:
    """Run everything, return path to scene.json."""
    raise NotImplementedError
