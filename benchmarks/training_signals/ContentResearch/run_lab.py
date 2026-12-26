"""Local-only CLI. Two fixed modes, exclusive outputs and no data arguments."""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"  # Current Python process only, before loading numerical libraries.

import numpy as np
import scipy

import settings as cfg
from study import run_one, summarize

PROGRAM = ("generator.py", "hazards.py", "study.py", "run_lab.py", "test_lab.py")


def commitment():
    records = []
    for name in ("PROTOCOL.md", "settings.py"):
        digest = sha256((HOME / name).read_bytes()).hexdigest()
        records.append(digest + "  " + name)
    if (HOME / "DESIGN.sha256").read_text(encoding="ascii").splitlines() != records:
        raise ValueError("The study design differs from its commitment")
    return sha256(("\n".join(records) + "\n").encode("ascii")).hexdigest()


def source_digest():
    return sha256(b"".join(name.encode("ascii") + b"\0" + sha256((HOME / name).read_bytes()).digest()
                           for name in PROGRAM)).hexdigest()


def main(args):
    if args not in (["pilot"], ["confirm"]):
        raise SystemExit("Choose exactly one fixed stage, pilot or confirm.")
    stage = args[0]
    design, source = commitment(), source_digest()
    destination = HOME / (stage + ".json")
    if destination.exists() or destination.is_symlink():
        raise SystemExit("A stage result already exists. This launcher preserves existing evidence.")
    seeds = cfg.PILOT if stage == "pilot" else cfg.CONFIRM
    records = []
    for index, seed in enumerate(seeds, 1):
        records.append({"seed": seed, "worlds": {world: run_one(seed, world) for world in cfg.WORLDS}})
        print(f"Completed simulated replicate {index} of {len(seeds)}.", flush=True)

    report = {
        "stage": stage,
        "scope": "Mathematical simulation only. No residents or external sources.",
        "commitment_sha256": design,
        "program_sha256": source,
        "versions": {"python": list(sys.version_info[:3]), "numpy": np.__version__, "scipy": scipy.__version__},
        "horizons_days": list(cfg.HORIZONS),
        "seed_unit": "One generated population, paired across arms and worlds",
        "summary": summarize(records, stage),
        "replicates": records,
    }
    payload = json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if design != commitment() or source != source_digest():
        raise ValueError("The source changed during measurement")
    with destination.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(payload)
    print(f"Saved the {stage} aggregate report in the lab folder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
