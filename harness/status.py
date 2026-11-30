"""One-screen status: python harness/status.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import RUN, STOP, totals, MISTRAL_TARGET

s = json.loads((RUN / "state.json").read_text()) if (RUN / "state.json").exists() else {}
m, d = totals()
cams = json.loads((RUN / "cameras.json").read_text()) if (RUN / "cameras.json").exists() else []
disc = len(list((RUN / "discovery").glob("*.json"))) if (RUN / "discovery").exists() else 0
ncam = 0
for f in (RUN / "discovery").glob("*.json") if (RUN / "discovery").exists() else []:
    try:
        x = json.loads(f.read_text()); ncam += len(x if isinstance(x, list) else x.get("cameras", []))
    except Exception:
        pass
print(f"Mistral €{m:.2f}/{MISTRAL_TARGET:.0f} | Modal ${max(d, s.get('modal_billed', 0)):.2f}/{__import__('common').MODAL_CAP+2:.0f} (est {d:.2f}, billed {s.get('modal_billed')}) "
      f"| {s.get('mode')} {s.get('started')}->{s.get('deadline')} fin={s.get('finished')} STOP={STOP.exists()}")
print(f"jobs ok/fail {s.get('jobs_done')}/{s.get('jobs_failed')} running {s.get('running')} queued {s.get('queued')} "
      f"conc {s.get('concurrency')} | discovery files {disc}, cameras found {ncam}, working {sum(c.get('ok', 0) for c in cams)} "
      f"| places ranked {s.get('places_ranked')}")
print(f"modules {s.get('modules_done')} | integration {s.get('integration')} | final {s.get('final')}")
log = RUN / "orchestrator.log"
if log.exists():
    print("last: " + log.read_text().strip().splitlines()[-1][:160])
