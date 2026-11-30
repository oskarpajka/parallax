"""Update screenshots for the owner: contact sheet of working camera frames (blurred) + viewer render if any."""
import json, sys, subprocess
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import RUN, WT

out = RUN / "snaps"; out.mkdir(exist_ok=True)
made = []
pl = RUN / "places.json"
if pl.exists():
    tiles = []
    for p in json.loads(pl.read_text())[:4]:
        fr = [cv2.imread(c["frame"]) for c in p["cams"] if c.get("frame")][:4]
        fr = [cv2.resize(f, (320, 180)) for f in fr if f is not None]
        if not fr:
            continue
        row = np.hstack(fr + [np.zeros((180, 320, 3), np.uint8)] * (4 - len(fr)))
        cv2.putText(row, f"{p['name'][:40]} ({p['n']} cams)", (8, 22), 0, 0.6, (0, 255, 255), 2)
        tiles.append(row)
    if tiles:
        cv2.imwrite(str(out / "places.jpg"), np.vstack(tiles)); made.append(str(out / "places.jpg"))
for wt in sorted(WT.glob("result-*")) + [WT / "integration-base"]:
    scene = next(iter(sorted(wt.glob("results/*/scene.json"))), None)
    if scene and (wt / "viewer/index.html").exists():
        js = f"""
const {{chromium}} = require('playwright');
(async () => {{ const b = await chromium.launch({{executablePath:'/opt/pw-browsers/chromium',args:['--use-gl=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist']}});
const p = await b.newPage({{viewport:{{width:1280,height:720}}}});
const s = require('http').createServer((q,r)=>require('fs').createReadStream('{wt}'+decodeURIComponent(q.url.split('?')[0])).on('error',()=>{{r.statusCode=404;r.end()}}).pipe(r)).listen(8765);
await p.goto('http://127.0.0.1:8765/viewer/index.html?scene=../{scene.relative_to(wt)}'); await p.waitForTimeout(8000);
await p.screenshot({{path:'{out}/viewer.png'}}); await b.close(); s.close(); }})();"""
        subprocess.run(["node", "-e", js], timeout=90, capture_output=True)
        if (out / "viewer.png").exists():
            made.append(str(out / "viewer.png"))
        break
print("\n".join(made))
