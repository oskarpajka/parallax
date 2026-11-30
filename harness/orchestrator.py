"""Parallax swarm orchestrator. Runs Mistral Vibe (GLM 5.3) agents headless with a budget gate.

  python harness/orchestrator.py --concurrency 10 --max 40 --hours 2          # full run
  python harness/orchestrator.py --test                                         # 2 discovery + 1 module N=2
Kill switch: touch STOP in repo root.  Status: python harness/status.py
"""
import argparse, asyncio, heapq, itertools, json, os, random, re, shutil, signal, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, RUN, STOP, WT, MISTRAL_TARGET, MISTRAL_HARD, MODAL_CAP, EUR_PER_USD, record, totals

HARNESS = Path(__file__).parent
PROMPTS = HARNESS / "prompts"
BASE = os.environ.get("PARALLAX_BASE", "claude/busy-hawking-yxc01i")
MODULES = ["grabber", "sync", "background", "pose", "splat", "blur", "projection", "viewer"]
MODAL_MODULES = {"pose", "splat", "blur"}
SOURCES = ["EarthCam", "SkylineWebcams", "webcamtaxi", "YouTube live streams",
           "city/state traffic & DOT cameras", "official tourism boards, city sites and other public webcam "
           "directories (e.g. windy.com webcams, worldcam, webcamera24, camstreamer, ipcamlive embeds)"]
CITIES = ["New York Times Square", "Tokyo Shibuya Crossing", "London (Abbey Road, Trafalgar Sq, Piccadilly)",
          "Venice (St Mark's Square, Rialto)", "Prague Old Town Square", "Dubrovnik Old Town",
          "Amsterdam (Dam Square, canals)", "Paris (Eiffel Tower, Trocadero)", "Rome (Trevi, Colosseum, Pantheon)",
          "Barcelona (La Rambla, Sagrada Familia)", "Las Vegas Strip", "Chicago (Michigan Ave, Navy Pier)",
          "Miami Beach / Ocean Drive", "Sydney Harbour / Circular Quay", "Hong Kong Victoria Harbour",
          "Seoul (Gwanghwamun, Gangnam)", "Rio de Janeiro Copacabana", "Jackson Hole Town Square",
          "Key West Duval Street / Mallory Square", "New Orleans Bourbon Street", "Dublin Temple Bar",
          "Krakow Main Market Square", "Budapest (Parliament, Chain Bridge)", "Munich Marienplatz",
          "Salzburg Old Town", "Zermatt / Matterhorn village", "Niagara Falls", "Istanbul (Taksim, Galata)",
          "Dubai (Burj Khalifa, Marina)", "Singapore Marina Bay", "Madrid Puerta del Sol",
          "Seattle Pike Place Market", "San Francisco (Golden Gate, Union Sq)", "Washington DC National Mall",
          "Toronto Yonge-Dundas Square", "Waikiki Beach Honolulu"]
EXTRA_CITIES = ["Naples Piazza del Plebiscito", "Florence Duomo / Ponte Vecchio", "Lisbon Praca do Comercio",
                "Vienna Stephansplatz", "Berlin Brandenburg Gate / Alexanderplatz", "Edinburgh Royal Mile",
                "Santorini Oia", "Reykjavik downtown", "Banff Avenue", "Interlaken Hoehematte",
                "Cape Town V&A Waterfront", "Bangkok Siam / Chao Phraya", "Osaka Dotonbori", "Kyoto Gion",
                "Taipei Ximending", "Mexico City Zocalo", "Buenos Aires Obelisco", "Vancouver Gastown",
                "Nashville Broadway", "Boston Faneuil Hall", "Philadelphia City Hall", "Austin 6th Street",
                "Saint Petersburg FL pier", "Daytona Beach", "Myrtle Beach boardwalk", "Gatlinburg Parkway",
                "Aspen downtown", "Park City Main Street", "Lake Tahoe Heavenly Village", "Sedona uptown",
                "Bruges Markt", "Brussels Grand Place", "Copenhagen Nyhavn", "Stockholm Gamla Stan",
                "Oslo Karl Johans gate", "Helsinki Senate Square", "Tallinn Old Town", "Riga Old Town",
                "Warsaw Old Town", "Gdansk Long Market", "Ljubljana Preseren Square", "Zagreb Ban Jelacic Sq",
                "Split Riva", "Kotor Old Town", "Athens Syntagma / Acropolis", "Valletta Malta",
                "Monaco Port Hercule", "Nice Promenade des Anglais", "Cannes Croisette", "Lucerne Chapel Bridge"]


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(RUN / "orchestrator.log", "a") as f:
        f.write(line + "\n")


def sh(cmd, cwd=ROOT, check=False, timeout=600):
    r = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise RuntimeError(f"{cmd}: {r.stderr[-500:]}")
    return r


def state_get():
    p = RUN / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def state_set(**kw):
    s = state_get(); s.update(kw)
    (RUN / "state.json").write_text(json.dumps(s, indent=1))


def render(name, **kw):
    t = (PROMPTS / name).read_text()
    for k, v in kw.items():
        t = t.replace("{{" + k + "}}", str(v))
    return t


class Sched:
    def __init__(self, conc, maxc, deadline):
        self.conc, self.maxc, self.deadline, self.t0 = conc, maxc, deadline, time.time()
        self.q, self.seq, self.running, self.procs = [], itertools.count(), {}, {}
        self.last_rl, self.done, self.failed, self.stopping = 0.0, 0, 0, False
        self.spent0 = totals()[0]

    def submit(self, job, prio=5):
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self.q, (prio, next(self.seq), job, fut))
        return fut

    def reserved(self):
        return sum(j["max_price"] * EUR_PER_USD + 0.3 for j in self.running.values())

    def can_launch(self, job):
        spent = totals()[0]
        return spent < MISTRAL_TARGET and spent + self.reserved() + job["max_price"] * EUR_PER_USD + 0.3 <= MISTRAL_HARD

    async def loop(self):
        last_pace = time.time()
        while True:
            if STOP.exists() and not self.stopping:
                self.stopping = True
                log("STOP file found: killing agents")
                for p in list(self.procs.values()):
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except Exception:
                        pass
                for _, _, _, fut in self.q:
                    if not fut.done():
                        fut.set_result(None)
                self.q.clear()
            if not self.stopping:
                while self.q and len(self.running) < self.conc:
                    prio, s, job, fut = self.q[0]
                    if not self.can_launch(job):
                        left = MISTRAL_HARD - totals()[0] - self.reserved() - 0.3
                        if totals()[0] < MISTRAL_TARGET and left > 0.15 and not self.running:
                            job["max_price"] = round(left / EUR_PER_USD, 2)   # shrink last jobs to fit
                            continue
                        if totals()[0] >= MISTRAL_TARGET or not self.running:
                            for _, _, _, f2 in self.q:
                                if not f2.done():
                                    f2.set_result(None)
                            self.q.clear()
                        break
                    heapq.heappop(self.q)
                    self.running[job["id"]] = job          # reserve the slot synchronously
                    asyncio.create_task(self._run(job, fut))
            if time.time() - last_pace > 60:
                last_pace = time.time(); self.pace()
            await asyncio.sleep(1.5)

    def pace(self):
        spent = totals()[0]
        frac = min(1.0, (time.time() - self.t0) / max(1, (self.deadline - self.t0) * 0.92))
        ideal = self.spent0 + (MISTRAL_TARGET - self.spent0) * frac
        old = self.conc
        avail = int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) / 1e6  # GB
        if avail < 2.5:
            self.conc = max(4, min(self.conc, len(self.running)) - 3)
        elif time.time() - self.last_rl > 180 and avail > 4:
            if spent < ideal * 0.9:
                self.conc = min(self.maxc, self.conc + 2)
            elif spent > ideal * 1.15:
                self.conc = max(4, self.conc - 2)
        if old != self.conc:
            log(f"pace: spent {spent:.1f} ideal {ideal:.1f} -> concurrency {self.conc}")
        state_set(concurrency=self.conc, running=len(self.running), queued=len(self.q),
                  jobs_done=self.done, jobs_failed=self.failed)

    async def _run(self, job, fut, attempt=0):
        jid = job["id"]
        self.running[jid] = job
        jdir = RUN / "jobs" / jid
        if jdir.exists():
            shutil.rmtree(jdir)
        jdir.mkdir(parents=True)
        (jdir / "prompt.md").write_text(job["prompt"])
        cwd = Path(job.get("cwd") or jdir)
        cmd = ["vibe", "--prompt-file", str(jdir / "prompt.md"), "--model", "glm53", "--auto-approve", "--trust",
               "--output", "text", "--workdir", str(cwd), "--output-dir", str(jdir / "out"),
               "--max-price", str(job["max_price"]), "--thinking", job.get("thinking", "high"), "--max-turns", str(job.get("max_turns", 120)),
               "--time-limit", str(job.get("time_limit", 1800))]
        env = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_TOKEN")}
        env.update(PATH=f"{HARNESS / 'bin'}:{env['PATH']}", PARALLAX_JOB_ID=jid,
                   PARALLAX_JOB_MODAL_CAP=str(job.get("modal_cap", 0.4)), PARALLAX_FINAL=job.get("final", "0"),
                   PARALLAX_RUN=str(RUN))
        t0 = time.time()
        with open(jdir / "agent.log", "w") as lf:
            p = await asyncio.create_subprocess_exec(*cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                                     start_new_session=True)
            self.procs[jid] = p
            try:
                await asyncio.wait_for(p.wait(), job.get("time_limit", 1800) + 120)
            except asyncio.TimeoutError:
                os.killpg(p.pid, signal.SIGKILL); await p.wait()
        self.procs.pop(jid, None)
        exp = jdir / "out" / "export.json"
        cost, usage, err = None, {}, ""
        if exp.exists():
            e = json.loads(exp.read_text())
            cost, usage, err = e.get("cost_usd"), e.get("usage") or {}, str(e.get("error") or "")
        if cost is None:   # price from tokens; no usage means the agent never ran -> no spend
            ti, tc, to = usage.get("input_tokens", 0), usage.get("cached_input_tokens", 0), usage.get("output_tokens", 0)
            cost = ((ti - tc) * 1.4 + tc * 0.14 + to * 4.4) / 1e6
        record("mistral", jid, "zai-glm-5-3", cost * EUR_PER_USD, usage.get("input_tokens", 0),
               usage.get("cached_input_tokens", 0), usage.get("output_tokens", 0))
        self.running.pop(jid, None)
        tail = (jdir / "agent.log").read_text(errors="ignore")[-3000:] + err
        if "did not start" in tail and attempt < 4:
            self.conc = max(4, self.conc - 2)
            log(f"vibe failed to start for {jid}: concurrency -> {self.conc}, retrying")
            await asyncio.sleep(30 + random.random() * 30)
            self.running[jid] = job
            return await self._run(job, fut, attempt + 1)
        if re.search(r"\b429\b|rate.?limit|too many requests", tail, re.I):
            self.last_rl = time.time()
            self.conc = max(2, int(self.conc * 0.75))
            log(f"rate limit on {jid}: concurrency -> {self.conc}")
            if attempt < 2 and cost < 0.2:
                await asyncio.sleep(20 + random.random() * 20)
                self.running[jid] = job
                return await self._run(job, fut, attempt + 1)
        ok = p.returncode == 0
        self.done += ok; self.failed += not ok
        log(f"job {jid} rc={p.returncode} €{cost * EUR_PER_USD:.2f} {time.time() - t0:.0f}s total €{totals()[0]:.2f}")
        if not fut.done():
            fut.set_result({"rc": p.returncode, "cost": cost, "dir": str(jdir)})


# ----------------------------------------------------------------------------- phases
async def cpu(cmd, cwd=ROOT, timeout=900):
    p = await asyncio.create_subprocess_shell(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(p.communicate(), timeout)
    except asyncio.TimeoutError:
        p.kill(); return 124, "timeout"
    return p.returncode, out.decode(errors="ignore")


async def discovery(S, pairs, tag="d", prio=6):
    (RUN / "discovery").mkdir(parents=True, exist_ok=True)
    futs = []
    for i, (city, src) in enumerate(pairs):
        jid = f"{tag}{i:03d}-{re.sub(r'[^a-z]', '', city.lower())[:14]}-{re.sub(r'[^a-z]', '', src.lower())[:8]}"
        out = RUN / "discovery" / f"{jid}.json"
        if out.exists():
            continue
        futs.append(S.submit(dict(id=jid, prompt=render("discovery.md", city=city, source=src, out=out),
                                  max_price=0.5, max_turns=60, time_limit=1200), prio))
    await asyncio.gather(*futs)


async def rank_places():
    rc, out = await cpu(f"{sys.executable} {HARNESS / 'probe.py'}", timeout=2400)
    log("probe: " + out.strip()[-200:])
    rc, out = await cpu(f"{sys.executable} {HARNESS / 'places.py'}", timeout=1800)
    log("places: " + out.strip()[-300:])
    pl = RUN / "places.json"
    if pl.exists():
        state_set(places_ranked=len(json.loads(pl.read_text())))


def worktree(name, branch, start):
    path = WT / name
    if path.exists():
        sh(["git", "worktree", "remove", "--force", str(path)])
    sh(["git", "branch", "-D", branch])
    sh(["git", "worktree", "prune"]); sh(["git", "worktree", "add", "-B", branch, str(path), start], check=True)
    return path


async def grade(path, tests, timeout=900):
    if sh(["git", "diff", "--name-only", BASE, "HEAD", "--", "tests/", "pytest.ini", "conftest.py"], cwd=path).stdout.strip():
        return 0.0, "modified tests"
    rc, out = await cpu(f"{sys.executable} -m pytest -q -x --timeout=300 -p no:cacheprovider {tests} 2>&1 | tail -15",
                        cwd=path, timeout=timeout)
    m = re.findall(r"(\d+) (passed|failed|error)", out)
    d = {k: int(n) for n, k in m}
    tot = d.get("passed", 0) + d.get("failed", 0) + d.get("error", 0)
    return (d.get("passed", 0) / tot if tot else 0.0), out[-600:]


async def best_of(S, name, n, prompt_name, tests, start, out_branch, prio=5, max_price=2.5, modal_cap=0.4, **kw):
    """Spawn n agents in worktrees, grade by tests, 2 reviewers break ties, winner -> out_branch."""
    prev = RUN / "results" / f"{name}.json"
    if prev.exists() and sh(["git", "rev-parse", "--verify", out_branch]).returncode == 0:
        res = json.loads(prev.read_text()); win = max(res, key=lambda r: r["tests"])
        log(f"best_of {name}: resumed winner {win['branch']} tests={win['tests']:.2f}")
        return win
    futs, paths = [], []
    for i in range(n):
        br = f"cand/{name}/{i}"
        jid = f"b-{name}-{i}"
        done = (RUN / "jobs" / jid / "out" / "export.json").exists() and (WT / f"{name}-{i}").exists() and \
            sh(["git", "rev-list", "--count", f"{start}..{br}"]).stdout.strip() not in ("", "0")
        if done:
            paths.append((br, WT / f"{name}-{i}")); continue
        path = worktree(f"{name}-{i}", br, start)
        paths.append((br, path))
        futs.append(S.submit(dict(id=f"b-{name}-{i}", cwd=str(path), max_price=max_price, max_turns=150,
                                  time_limit=2700, modal_cap=modal_cap,
                                  prompt=render(prompt_name, module=name, tests=tests, base=BASE, idx=i, n=n, **kw)),
                             prio))
    await asyncio.gather(*futs)
    for br, path in paths:   # commit leftovers so graders/reviewers see everything
        sh("git add -A && git commit -qm 'agent: uncommitted work' || true", cwd=path)
    scores = await asyncio.gather(*[grade(p, tests) for _, p in paths])
    res = [{"branch": br, "path": str(p), "tests": s, "log": o} for (br, p), (s, o) in zip(paths, scores)]
    res.sort(key=lambda r: -r["tests"])
    top = [r for r in res if r["tests"] > 0][:4] or res[:2]
    if len(top) > 1 and not S.stopping and os.environ.get("NO_REVIEW") != "1":
        listing = "\n".join(f"- {r['branch']} (worktree {r['path']}), tests passed fraction {r['tests']:.2f}" for r in top)
        rfuts = [S.submit(dict(id=f"r-{name}-{k}", cwd=str(ROOT), max_price=0.8, max_turns=50, time_limit=1200,
                               prompt=render("review.md", module=name, base=BASE, listing=listing, k=k,
                                             out=RUN / "reviews" / f"{name}-{k}.json")), 3) for k in (0, 1)]
        (RUN / "reviews").mkdir(exist_ok=True)
        await asyncio.gather(*rfuts)
        for k in (0, 1):
            try:
                rank = json.loads((RUN / "reviews" / f"{name}-{k}.json").read_text())["ranking"]
                for pos, b in enumerate(rank):
                    for r in top:
                        if r["branch"] == b:
                            r["review"] = r.get("review", 0) + (len(top) - pos) / len(top)
            except Exception as e:
                log(f"review {name}-{k} unreadable: {e}")
    win = max(res, key=lambda r: (r["tests"] + 0.05 * r.get("review", 0)))
    sha = sh(["git", "rev-parse", win["branch"]]).stdout.strip()
    sh(["git", "branch", "-f", out_branch, sha])
    (RUN / "results").mkdir(exist_ok=True)
    (RUN / "results" / f"{name}.json").write_text(json.dumps(res, indent=1))
    log(f"best_of {name}: winner {win['branch']} tests={win['tests']:.2f} -> {out_branch}")
    return win


N_OVERRIDE = {"projection": 2, "viewer": 2}


async def build(S, modules, n):
    wins = await asyncio.gather(*[best_of(S, m, N_OVERRIDE.get(m, n), "build.md", f"tests/test_{m}.py", BASE, f"candidate/{m}", max_price=float(os.environ.get("BUILD_MAX", 2.5)),
                                          modal_cap=0.5 if m in MODAL_MODULES else 0.05) for m in modules])
    st = state_get().get("modules_done", {})
    st.update({m: round(w["tests"], 2) for m, w in zip(modules, wins)})
    state_set(modules_done=st)


async def integrate(S, n=int(os.environ.get("INTEG_N", 5))):
    sh(["git", "branch", "-D", "integration-base"])
    path = worktree("integration-base", "integration-base", BASE)
    for m in MODULES:
        r = sh(["git", "merge", "--no-edit", "-X", "theirs", f"candidate/{m}"], cwd=path)
        if r.returncode:
            sh("git add -A && git commit -qm 'merge: take candidate on conflict' || true", cwd=path)
    win = await best_of(S, "integration", n, "integrate.md", "tests/", "integration-base", "integration",
                        prio=2, max_price=float(os.environ.get("INTEG_MAX", 4.0)), modal_cap=1.0)
    state_set(integration=round(win["tests"], 2))


async def final_run(S):
    places = json.loads((RUN / "places.json").read_text()) if (RUN / "places.json").exists() else []
    if not places:
        log("final: no places.json"); return
    p = places[0]
    slug = re.sub(r"[^a-z0-9]+", "-", p["name"].lower()).strip("-")[:30]
    cfg = RUN / f"place-{slug}.json"
    cfg.write_text(json.dumps(p, indent=1, default=str))
    path = worktree(f"result-{slug}", f"result/{slug}", "integration")
    await S.submit(dict(id=f"final-{slug}", cwd=str(path), max_price=float(os.environ.get("FINAL_MAX", 6.0)), max_turns=200, time_limit=3600,
                        modal_cap=float(os.environ.get("FINAL_MODAL_CAP", 14)), final="1",
                        prompt=render("final.md", place=p["name"], cfg=cfg, slug=slug)), 1)
    sh("git add -A && git commit -qm 'final: leftover result files' || true", cwd=path)
    state_set(final=f"result/{slug}")


async def filler(S, start_idx=0):
    """Keep spending usefully until the target: more regions, more candidates, review/improve passes."""
    extra = iter([(c, s) for c in EXTRA_CITIES for s in SOURCES[:4] + SOURCES[5:]])
    k = start_idx
    while not S.stopping and time.time() < S.deadline - 600 and totals()[0] < MISTRAL_TARGET - 0.5:
        if len(S.q) > 4:
            await asyncio.sleep(20); continue
        k += 1
        kind = 1 + k % 2
        if kind == 0:
            batch = list(itertools.islice(extra, 8))
            if batch:
                await discovery(S, batch, tag=f"x{k:02d}", prio=8)
                await rank_places()
                continue
        branch = "integration" if sh(["git", "rev-parse", "--verify", "integration"]).returncode == 0 else None
        if kind == 1 or not branch:
            weak = sorted(state_get().get("modules_done", {}).items(), key=lambda x: x[1])
            if weak:
                m = weak[0][0] if weak[0][1] < 1 else random.choice(MODULES)
                await best_of(S, f"{m}-x{k}", 3, "build.md", f"tests/test_{m}.py", f"candidate/{m}",
                              f"extra/{m}-x{k}", prio=8, max_price=2.0, modal_cap=0.3 if m in MODAL_MODULES else 0.05,
                              )
                continue
        if branch:
            await best_of(S, f"improve-x{k}", 3, "improve.md", "tests/", branch, f"improve/x{k}", prio=8,
                          max_price=2.0, modal_cap=0.2, focus=random.choice(
                              ["viewer performance on NVIDIA RTX (WebGPU, GPU sort, 1M splats @60fps) with WebGL2 fallback", "local CUDA backend for pose/splat on RTX + cross-platform (Windows/macOS) install", "viewer UX and performance", "pose robustness on real webcam frames",
                               "background extraction quality", "privacy blurring recall", "docs and README",
                               "live projection blending", "error handling in grabber"]))
        else:
            await asyncio.sleep(30)


async def modal_watch(S):
    while not S.stopping:
        r = sh("modal billing summary 2>/dev/null | grep -i 'Billed Cost' | grep -oE '[0-9.]+' | tail -1", timeout=60)
        try:
            billed = float(r.stdout.strip() or 0)
        except ValueError:
            billed = 0
        est = totals()[1]
        state_set(modal_billed=billed, modal_est=round(est, 2))
        if max(billed, est) >= MODAL_CAP:
            (RUN / "STOP_MODAL").touch()
            log(f"Modal cap reached (billed {billed}, est {est:.2f}): stopping Modal apps")
            sh("modal app list --json 2>/dev/null | python3 -c \"import json,sys;[print(a.get('App ID') or a.get('app_id')) "
               "for a in json.load(sys.stdin) if str(a.get('State','')).lower().startswith(('deployed','running','ephemeral'))]\" "
               "| xargs -r -n1 modal app stop", timeout=120)
        await asyncio.sleep(300)


ROUND2 = {
    "splat": "parallax/splat*.py: replace/upgrade the trainer with the gsplat library (CUDA locally when "
             "torch.cuda.is_available(), Modal otherwise; keep the hand-written trainer as CPU fallback). Densify/prune, "
             "SH degree 1-3, 300k-500k gaussians within 8 GB VRAM, 7k-15k iters, report PSNR on a held-out view. "
             "Validate on tests/synth via `pmodal -- python -m pytest -q -m modal tests/test_splat.py` (PSNR>18).",
    "viewer": "viewer/: start from the first webcam's viewpoint (its K/R/t) with correct FOV, sensible orbit target "
              "from a robust (percentile) splat bbox, sane frustum sizes scaled to the scene; WebGPU path tuned for "
              "RTX (GPU sort, 1M splats @60fps), WebGL2 fallback; nicer UI (camera thumbnails, live/stale badge).",
    "cams": "parallax/pipeline.py + parallax/grabber.py + harness-independent camera selection: pick the subset "
            "of a place's public cameras that maximises overlapping static views (feature matching between blurred "
            "backgrounds), drop stale/looping/recorded feeds (check the image changes over time), more frames per cam "
            "for cleaner backgrounds; robust pose (VGGT on Modal with fallback). Use run/place-times-square.json.",
}


async def round2(S, n):
    start = "result/times-square"
    wins = await asyncio.gather(*[best_of(S, f"r2-{k}", n, "round2.md", "tests/", start, f"r2/{k}", prio=3,
                                          max_price=float(os.environ.get("R2_MAX", 3.5)), modal_cap=0.6, focus=f)
                                  for k, f in ROUND2.items()])
    path = worktree("r2-merged", "r2/merged", start)
    for k in ROUND2:
        if sh(["git", "merge", "--no-edit", f"r2/{k}"], cwd=path).returncode:
            sh("git merge --abort", cwd=path); log(f"round2: r2/{k} conflicts, skipped")
    state_set(round2={k: round(w["tests"], 2) for k, w in zip(ROUND2, wins)})
    await S.submit(dict(id="final2", cwd=str(path), max_price=float(os.environ.get("FINAL_MAX", 6)), max_turns=200,
                        time_limit=3600, modal_cap=float(os.environ.get("FINAL_MODAL_CAP", 10)), final="1",
                        prompt=render("final.md", place="Times Square", cfg=RUN / "place-times-square.json",
                                      slug="times-square") + "\nThis is a RE-RUN with improved modules: overwrite "
                                      "results/times-square with a much sharper result; compare PSNR with the old one."), 1)
    sh("git add -A && git commit -qm 'final2: leftover result files' || true", cwd=path)
    log("round2 done")


async def main(a):
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / ".modal_env").write_text("".join(f"{k}={os.environ[k]}\n" for k in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
                                            if k in os.environ))
    os.chmod(RUN / ".modal_env", 0o600)
    S = Sched(a.concurrency, a.max, time.time() + a.hours * 3600)
    state_set(started=time.strftime("%H:%M"), deadline=time.strftime("%H:%M", time.localtime(S.deadline)),
              mode="test" if a.test else "full")
    loop_task = asyncio.create_task(S.loop())
    asyncio.create_task(modal_watch(S))
    if a.round2:
        await round2(S, a.n)
    elif a.test:
        await asyncio.gather(discovery(S, [(CITIES[0], SOURCES[0]), (CITIES[1], SOURCES[3])], tag="t"),
                             build(S, ["background"], 2))
        await rank_places()
    else:
        async def p1():
            pass  # discovery budget reallocated to the pipeline (owner decision)
            await rank_places()
        async def p2():
            await build(S, MODULES, a.n)
            await integrate(S)
        await asyncio.gather(p1(), p2())
        if not S.stopping:
            await asyncio.gather(final_run(S), filler(S))
    log(f"orchestrator finished: Mistral €{totals()[0]:.2f}, Modal ${totals()[1]:.2f}")
    state_set(finished=time.strftime("%H:%M"))
    loop_task.cancel()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--max", type=int, default=40)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--round2", action="store_true")
    a = ap.parse_args()
    a.max = min(a.max, 40)
    asyncio.run(main(a))
