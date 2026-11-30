"""Cluster working cameras within ~300 m, rank places, run 2 vision verifiers per top place,
write run/places.md + run/places.json."""
import json, math, os, re, sys, concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import RUN, record, totals, MISTRAL_HARD



def hav(a, b):
    R = 6371000
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(x))


def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())[:24]


def dhash(path):
    import cv2
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    g = cv2.resize(g, (17, 16), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def dedupe(g):
    """Drop cameras whose frame is near-identical to one already kept (same feed under another URL)."""
    kept, hs = [], []
    for c in g:
        h = dhash(c["frame"]) if c.get("frame") else None
        if h is not None and any((h != k).sum() < 20 for k in hs):
            continue
        kept.append(c); hs.append(h) if h is not None else None
    return kept


def cluster(cams, dist=300):
    par = list(range(len(cams)))
    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            a, b = cams[i], cams[j]
            close = hav((a["lat"], a["lon"]), (b["lat"], b["lon"])) <= dist
            same = norm(a.get("place")) and norm(a.get("place")) == norm(b.get("place")) and \
                hav((a["lat"], a["lon"]), (b["lat"], b["lon"])) < 1500
            if close or same:
                par[f(i)] = f(j)
    groups = {}
    for i, c in enumerate(cams):
        groups.setdefault(f(i), []).append(c)
    return list(groups.values())


def bearing(a, b):
    y = math.sin(math.radians(b[1] - a[1])) * math.cos(math.radians(b[0]))
    x = math.cos(math.radians(a[0])) * math.sin(math.radians(b[0])) - \
        math.sin(math.radians(a[0])) * math.cos(math.radians(b[0])) * math.cos(math.radians(b[1] - a[1]))
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def geo_overlap(g):
    """Fraction of cameras whose stated heading points within 60 deg of the cluster centroid."""
    lat = sum(c["lat"] for c in g) / len(g); lon = sum(c["lon"] for c in g) / len(g)
    hits = n = 0
    for c in g:
        h = c.get("heading_deg")
        if not isinstance(h, (int, float)):
            continue
        n += 1
        if hav((c["lat"], c["lon"]), (lat, lon)) < 25:
            hits += 1; continue
        d = abs((bearing((c["lat"], c["lon"]), (lat, lon)) - h + 180) % 360 - 180)
        hits += d < 60
    return hits / n if n else 0.5


def verify(place, k):
    """Verifier agent: Vibe + DeepSeek (vision) looks at the frames and judges overlap."""
    import subprocess, tempfile
    frames = [c for c in place["cams"] if c.get("frame")][:8]
    if len(frames) < 2 or totals()[0] > MISTRAL_HARD - 1:
        return None
    d = Path(tempfile.mkdtemp(prefix="verify-", dir=RUN))
    out = d / "verdict.json"
    listing = "\n".join(f"image {i}: {c['frame']} ({c.get('name','')})" for i, c in enumerate(frames))
    prompt = (f"Verifier #{k}. Open and look at each of these {len(frames)} webcam frames, claimed to show "
              f"'{place['name']}' from different public cameras:\n{listing}\n"
              "Ignore people (never describe or identify anyone). Decide which images show the place and which pairs "
              "show overlapping STATIC structure (same buildings/facades/landmarks) usable for multi-view 3D "
              f"reconstruction. Write ONLY this JSON to {out}: {{\"same_place\":[indices],\"overlap_pairs\":[[i,j],...],"
              "\"overlap_score\":0..1,\"note\":\"short\"}. Then reply DONE.")
    try:
        subprocess.run(["vibe", "-p", prompt, "--model", "dsv", "--auto-approve", "--trust", "--output", "text",
                        "--workdir", str(d), "--output-dir", str(d / "out"), "--max-turns", "30",
                        "--max-price", "0.5", "--time-limit", "600"], capture_output=True, timeout=700)
    except Exception:
        pass
    try:
        e = json.loads((d / "out" / "export.json").read_text()); u = e.get("usage") or {}
        record("vision", f"verify-{norm(place['name'])}-{k}", "deepseek-v4-1-flash", e.get("cost_usd") or 0,
               u.get("input_tokens", 0), u.get("cached_input_tokens", 0), u.get("output_tokens", 0))
    except Exception:
        pass
    try:
        return json.loads(out.read_text())
    except Exception as ex:
        return {"error": str(ex)[:200]}


def main(top=25):
    cams = [c for c in json.loads((RUN / "cameras.json").read_text()) if c.get("ok")]
    cams = [c for c in cams if isinstance(c.get("lat"), (int, float)) and isinstance(c.get("lon"), (int, float))]
    places = []
    for g in map(dedupe, cluster(cams)):
        names = sorted({c.get("place") or c.get("name", "") for c in g}, key=lambda s: -sum(
            (c.get("place") or c.get("name")) == s for c in g))
        places.append({"name": names[0], "city": g[0].get("city", ""), "n": len(g),
                       "lat": sum(c["lat"] for c in g) / len(g), "lon": sum(c["lon"] for c in g) / len(g),
                       "geo_overlap": round(geo_overlap(g), 2), "cams": g})
    places.sort(key=lambda p: (-p["n"], -p["geo_overlap"]))
    cand = [p for p in places if p["n"] >= 2][:top]
    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda pk: verify(*pk), [(p, k) for p in cand for k in (0, 1)]))
    for i, p in enumerate(cand):
        vs = [v for v in res[2 * i:2 * i + 2] if v and "overlap_score" in v]
        p["verifiers"] = res[2 * i:2 * i + 2]
        p["vision_overlap"] = round(sum(float(v["overlap_score"]) for v in vs) / len(vs), 2) if vs else None
        same = [len(v.get("same_place", [])) for v in vs]
        p["confirmed"] = min(same) if same else 0
        p["score"] = round(p["confirmed"] * (p["vision_overlap"] or 0) + 0.25 * p["n"] * p["geo_overlap"], 2)
    cand.sort(key=lambda p: -p["score"])
    (RUN / "places.json").write_text(json.dumps(cand, indent=1, default=str))
    L = ["# Top places (multi-view public webcams)", "",
         f"Working cameras: {len(cams)}; clusters with >=2 cams: {sum(p['n'] >= 2 for p in places)}", "",
         "| # | place | city | cams | verified same-place | overlap (vision) | heading overlap | score |",
         "|---|---|---|---|---|---|---|---|"]
    for i, p in enumerate(cand[:20], 1):
        L.append(f"| {i} | {p['name']} | {p['city']} | {p['n']} | {p['confirmed']} | {p['vision_overlap']} | "
                 f"{p['geo_overlap']} | {p['score']} |")
    L += ["", "Sources per place are in places.json (urls, terms notes, verifier notes)."]
    (RUN / "places.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:8]))


if __name__ == "__main__":
    main()
