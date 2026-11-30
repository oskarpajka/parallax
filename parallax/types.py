"""Shared types and conventions (all modules use these).

Conventions
- Images: numpy uint8 HxWx3, **RGB**.
- Camera (OpenCV): x right, y down, z forward. World->camera: X_c = R @ X_w + t. K is 3x3 pixels.
- World: y is up for synthetic scenes; real scenes are whatever pose estimation returns (gauge free).
- Timestamps: float seconds, UNIX epoch (capture time on our side).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Frame:
    cam_id: str
    t: float                      # capture timestamp (s)
    image: np.ndarray             # HxWx3 uint8 RGB


@dataclass
class CameraSource:
    cam_id: str
    url: str                      # HLS .m3u8, MJPEG, snapshot jpg, YouTube watch URL or page URL
    kind: str | None = None       # 'hls' | 'mjpeg' | 'snapshot' | 'youtube' | 'page' (None = auto)
    meta: dict = field(default_factory=dict)


@dataclass
class CameraPose:
    cam_id: str
    K: np.ndarray                 # 3x3
    R: np.ndarray                 # 3x3 world->camera
    t: np.ndarray                 # (3,)
    width: int
    height: int

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def to_json(self) -> dict:
        return {"id": self.cam_id, "K": self.K.tolist(), "R": self.R.tolist(), "t": self.t.tolist(),
                "width": self.width, "height": self.height}

    @staticmethod
    def from_json(d: dict) -> "CameraPose":
        return CameraPose(d["id"], np.array(d["K"], float), np.array(d["R"], float), np.array(d["t"], float),
                          int(d["width"]), int(d["height"]))


@dataclass
class PoseResult:
    poses: dict[str, CameraPose]
    points: np.ndarray            # (N,3) sparse/dense world points
    colors: np.ndarray            # (N,3) uint8 RGB
