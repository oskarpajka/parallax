"""Stream grabber (CPU). Pulls frames from public webcams: HLS (.m3u8), MJPEG (multipart), snapshot
images (refreshing .jpg/.png), YouTube live (via yt-dlp), and camera pages (find the embedded feed)."""
from parallax.types import CameraSource, Frame


def detect_kind(url: str) -> str:
    """Return 'hls' | 'mjpeg' | 'snapshot' | 'youtube' | 'page' from the URL alone (no network)."""
    raise NotImplementedError


def resolve(source: CameraSource) -> CameraSource:
    """Network-resolve a source to a directly grabbable one (kind set; page/youtube -> stream URL)."""
    raise NotImplementedError


def grab_frames(source: CameraSource, n: int, interval_s: float = 1.0, timeout_s: float = 60) -> list[Frame]:
    """Grab n RGB frames about interval_s apart. Timestamps strictly increasing. Raise on total failure."""
    raise NotImplementedError
