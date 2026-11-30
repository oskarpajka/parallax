"""Shared paths, budget constants and the spend ledger (spend.csv)."""
import csv, fcntl, os, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get("PARALLAX_RUN", ROOT / "run"))
SPEND = RUN / "spend.csv"
STOP = ROOT / "STOP"
WT = Path(os.environ.get("PARALLAX_WT", ROOT.parent / "wt"))

MISTRAL_TARGET = float(os.environ.get("MISTRAL_TARGET", 188))
MISTRAL_HARD = float(os.environ.get("MISTRAL_HARD", 189))
# GLM 5.3 list price is USD per 1M tokens (1.4 in / 0.14 cached / 4.4 out). We count USD 1:1 as EUR
# (conservative: never undercounts). Set EUR_PER_USD<1 if your credit is billed with conversion.
EUR_PER_USD = float(os.environ.get("EUR_PER_USD", 1.0))
MODAL_CAP = float(os.environ.get("MODAL_CAP", 26.0))      # stop launching GPU at this; hard limit 28
GPU_RATE = {"T4": 0.59, "L4": 0.80, "A10G": 1.10, "A100": 2.10, "A100-40GB": 2.10,
            "A100-80GB": 2.50, "L40S": 1.95, "H100": 3.95}

FIELDS = ["ts", "kind", "job", "model", "input_tokens", "cached_tokens", "output_tokens",
          "cost_eur", "mistral_total_eur", "modal_total_usd"]


def _rows():
    if not SPEND.exists():
        return []
    with open(SPEND) as f:
        return list(csv.DictReader(f))


def totals():
    m = d = 0.0
    for r in _rows():
        c = float(r["cost_eur"] or 0)
        if r["kind"] == "modal":
            d += c
        else:
            m += c
    return m, d


def job_modal_total(job):
    return sum(float(r["cost_eur"]) for r in _rows() if r["kind"] == "modal" and r["job"] == job)


def record(kind, job, model, cost, tin=0, tcached=0, tout=0):
    RUN.mkdir(parents=True, exist_ok=True)
    lock = open(RUN / ".spend.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        m, d = totals()
        if kind == "modal":
            d += cost
        else:
            m += cost
        new = not SPEND.exists()
        with open(SPEND, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(dict(ts=time.strftime("%H:%M:%S"), kind=kind, job=job, model=model,
                            input_tokens=tin, cached_tokens=tcached, output_tokens=tout,
                            cost_eur=round(cost, 5), mistral_total_eur=round(m, 4),
                            modal_total_usd=round(d, 4)))
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
    return m, d
