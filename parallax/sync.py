"""Frame time sync (CPU). Groups frames from several cameras into near-simultaneous sets."""
from parallax.types import Frame


def align(frames_by_cam: dict[str, list[Frame]], tolerance_s: float = 0.5) -> list[dict[str, Frame]]:
    """Return groups (dict cam_id -> Frame), one frame per camera, each frame within tolerance_s of the group
    median time, sorted by time, no frame used twice. Cameras missing in a window are omitted from that group;
    only groups with >= 2 cameras are returned."""
    raise NotImplementedError


def estimate_clock_offsets(frames_by_cam: dict[str, list[Frame]]) -> dict[str, float]:
    """Estimate per-camera latency offset (s) relative to the first camera from image-change signals
    (e.g. global brightness/motion events). Return {cam_id: offset}; first camera 0.0."""
    raise NotImplementedError
