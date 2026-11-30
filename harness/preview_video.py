"""Short blurred timelapse grid of the top place's live snapshot cams -> run/snaps/preview.mp4"""
import json, sys, time, subprocess
from pathlib import Path
import cv2, numpy as np, requests
sys.path.insert(0, str(Path(__file__).parent))
from common import RUN
from probe import privacy_blur, UA

p = json.loads((RUN / "places.json").read_text())[0]
cams = [c for c in p["cams"] if c.get("kind") in ("snapshot", "page->snapshot", "cached")][:6]
d = RUN / "snaps" / "vid"; d.mkdir(parents=True, exist_ok=True)
for k in range(int(sys.argv[1]) if len(sys.argv) > 1 else 30):
    tiles = []
    for c in cams:
        try:
            a = cv2.imdecode(np.frombuffer(requests.get(c["url"], headers=UA, timeout=8).content, np.uint8), 1)
            a = privacy_blur(cv2.resize(a, (426, 240)))
        except Exception:
            a = np.zeros((240, 426, 3), np.uint8)
        cv2.putText(a, c.get("name", "")[:38], (6, 230), 0, 0.45, (0, 255, 255), 1)
        tiles.append(a)
    while len(tiles) % 3:
        tiles.append(np.zeros((240, 426, 3), np.uint8))
    g = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    cv2.putText(g, f"{p['name']}  {time.strftime('%H:%M:%S UTC')}", (8, 22), 0, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(d / f"{k:03d}.jpg"), g)
    time.sleep(2)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "4", "-i", str(d / "%03d.jpg"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(RUN / "snaps" / "preview.mp4")])
print(RUN / "snaps" / "preview.mp4")
