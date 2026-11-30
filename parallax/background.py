"""Static background extraction (CPU): remove people/cars by robust temporal statistics."""
import numpy as np


def extract_background(images: list[np.ndarray]) -> np.ndarray:
    """images: list of HxWx3 uint8 RGB from ONE fixed camera over time. Return HxWx3 uint8 static scene
    with transient objects removed. Must tolerate slight global brightness drift and small jitter."""
    raise NotImplementedError


def foreground_mask(image: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Return HxW bool mask of pixels that differ from background (moving objects)."""
    raise NotImplementedError
