"""Face and licence-plate blurring. backend='modal': strong detector on a Modal GPU; backend='cpu': OpenCV
(e.g. YuNet/Haar + plate heuristic). Detection only for anonymisation, never identification."""
import numpy as np

SUPPORTED_LABELS = ("face", "plate")


def detect_sensitive(image: np.ndarray, backend: str = "auto") -> list[dict]:
    """Return [{'label': 'face'|'plate', 'box': [x0,y0,x1,y1], 'score': float}] for RGB image."""
    raise NotImplementedError


def blur_regions(image: np.ndarray, boxes: list, strength: float = 1.0) -> np.ndarray:
    """Return copy with each box irreversibly blurred/pixelated (pad boxes ~15%)."""
    raise NotImplementedError


def blur_sensitive(image: np.ndarray, backend: str = "auto") -> tuple[np.ndarray, list[dict]]:
    """detect + blur. Returns (blurred image, detections)."""
    raise NotImplementedError
