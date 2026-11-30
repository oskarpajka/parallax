"""Cluster working cameras within ~300 m, rank places, run 2 vision verifiers per top place,
write run/places.md + run/places.json."""
import base64, json, math, os, re, sys, concurrent.futures as cf
from pathlib import Path
import requests
sys.path.insert(0, str(Path(__file__).parent))
from common import RUN, record, totals, MISTRAL_HARD

VISION_MODEL = "mistral-medium-latest"
VPRICE = (0.4 * 1.2, 2.0 * 1.2)   # USD/M in,out (approx, padded)


def hav(a, b):
    R = 6371000
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(x))


def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())[:24]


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
    frames = [c for c in place["cams"] if c.get("frame")][:8]
    if len(frames) < 2 or totals()[0] > MISTRAL_HARD - 1:
        return None
    content = [{"type": "text", "text": (
        f"Verifier #{k}. These {len(frames)} webcam frames are claimed to show '{place['name']}' from "
        "different public cameras. Ignore people (do not describe or identify anyone). For each image index say "
        "which other indices show overlapping STATIC structure (same buildings/facades/landmarks) usable for "
        "multi-view 3D reconstruction. Reply ONLY JSON: {\"same_place\":[indices that show the place],"
        "\"overlap_pairs\":[[i,j],...],\"overlap_score\":0..1,\"note\":\"short\"}")}]
    for i, c in enumerate(frames):
        b = base64.b64encode(Path(c["frame"]).read_bytes()).decode()
        content += [{"type": "text", "text": f"image {i}: {c.get('name','')}"},
                    {"type": "image_url", "image_url": f"data:image/jpeg;base64,{b}"}]
    try:
        r = requests.post("https://api.mistral.ai/v1/chat/completions", timeout=180,
                          headers={"Authorization": "Bearer " + os.environ["MISTRAL_API_KEY"]},
                          json={"model": VISION_MODEL, "messages": [{"role": "user", "content": content}],
                                "response_format": {"type": "json_object"}, "temperature": 0.2 + 0.3 * k})
        j = r.json()
        u = j.get("usage", {})
        record("vision", f"verify-{norm(place['name'])}-{k}", VISION_MODEL,
               (u.get("prompt_tokens", 0) * VPRICE[0] + u.get("completion_tokens", 0) * VPRICE[1]) / 1e6,
               u.get("prompt_tokens", 0), 0, u.get("completion_tokens", 0))
        return json.loads(j["choices"][0]["message"]["content"])
    except Exception as e:
        return {"error": str(e)[:200]}


def main(top=25):
    cams = [c for c in json.loads((RUN / "cameras.json").read_text()) if c.get("ok")]
    cams = [c for c in cams if isinstance(c.get("lat"), (int, float)) and isinstance(c.get("lon"), (int, float))]
    places = []
    for g in cluster(cams):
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
