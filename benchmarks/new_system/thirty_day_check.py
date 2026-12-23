"""The 30-day check promised in the evaluation plan, on the forecasts stored at the final evaluation.

On 22 December 2026 no reserved case was 30 days old, so the 30-day
forecasts could not be tested. They were stored, with a hash, in
``reports/final_evaluation/stored_forecasts.parquet``. This script scores
them once the cases are old enough.

The rule was written down on 22 December, before any 30-day outcome
existed (docs/product/final_evaluation.md): the 30-day figure stays in
the product if, on answered requests, the average 30-day forecast of the
released model is within 0.05 of the share that closed. Otherwise it is
removed.

    python benchmarks/new_system/thirty_day_check.py             # the real check, from 20 January 2027
    python benchmarks/new_system/thirty_day_check.py --rehearse  # development data, 14-day horizon, compared with the rehearsal report

The real check refuses to run on data that end before 20 January 2027,
so that nobody looks early at half the answers. It writes its result
once and refuses to overwrite it without a written reason.

Nothing is refitted. The stored forecasts are matched to the City's
later records through the keyed hash, which needs the key that was used
on 22 December (``data/ops/match_salt`` or ``B311_MATCH_SALT``).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311 import holdout
from b311.asof import as_of
from b311.config import FINAL_HOLDOUT_START
from b311.dataset import build_cases
from b311.ops.registry import match_keys
from b311.release import data_cutoff
from b311.schema import NEW_SYSTEM
from b311.snapshot import SnapshotStore
from b311.target import horizon_labels, outcome_frame

DUE = pd.Timestamp("2027-01-20 00:00:00")
LIMIT = 0.05
RESULT = "thirty_day_check.json"


def check(stored: pd.DataFrame, cases: pd.DataFrame, salt: bytes, *, reserved_start: pd.Timestamp, data_end: pd.Timestamp, horizon: int, models) -> dict:
    """Score stored forecasts at one horizon against outcomes as recorded by ``data_end``."""
    view = as_of(cases[cases["source_system"] == NEW_SYSTEM], data_end).reset_index(drop=True)
    reserved = view[view["opened_at"] >= reserved_start].reset_index(drop=True)
    labels = horizon_labels(outcome_frame(reserved, data_end).reset_index(drop=True))
    now = pd.DataFrame({"match_key": match_keys(reserved["case_key"], salt).to_numpy(), "label": labels[f"closed_within_{int(horizon)}d"].to_numpy(dtype="float64")})
    merged = stored.merge(now, on="match_key", how="left", validate="one_to_one", indicator=True)
    found = (merged["_merge"] == "both").to_numpy()
    if found.mean() < 0.5:
        raise RuntimeError(f"only {found.sum():,} of {len(stored):,} stored forecasts could be matched to a case. The key is probably not the one used when they were stored.")
    y = merged["label"].to_numpy(dtype="float64")
    known = found & ~np.isnan(y)
    answered = (merged["status"] == "supported").to_numpy()
    out = {"horizon_days": int(horizon), "data_end": str(data_end), "stored_forecasts": int(len(stored)), "matched_to_a_case": int(found.sum()),
           "no_longer_in_the_city_file": int((~found).sum()), "old_enough": int(known.sum()), "answered_and_old_enough": int((known & answered).sum()), "models": {}}
    for name in models:
        p = merged[f"{name}__closed_within_{int(horizon)}d"].to_numpy(dtype="float64")
        row = {}
        for group, mask in (("answered requests", known & answered), ("all requests", known)):
            if mask.sum():
                row[group] = {"scored": int(mask.sum()), "share_closed": float(y[mask].mean()), "average_forecast": float(p[mask].mean()),
                              "gap": float(p[mask].mean() - y[mask].mean()), "brier": float(np.mean((p[mask] - y[mask]) ** 2))}
        out["models"][name] = row
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rehearse", action="store_true")
    parser.add_argument("--snapshot", help="snapshot id (default: the latest)")
    parser.add_argument("--rerun-reason")
    args = parser.parse_args(argv)
    store = SnapshotStore()
    manifest = store.load_manifest(args.snapshot)
    cases, _ = build_cases(store, manifest["snapshot_id"], sources=["new_system"], log=lambda _m: None)

    if args.rehearse:
        folder = ROOT / "reports" / "final_evaluation_rehearsal"
        report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        stored = pd.read_parquet(ROOT / "outputs" / "final_evaluation_rehearsal" / "stored_forecasts.parquet")
        cases = as_of(cases[cases["source_system"] == NEW_SYSTEM], FINAL_HOLDOUT_START)
        result = check(stored, cases, b"rehearsal", reserved_start=pd.Timestamp(report["reserved_start"]), data_end=FINAL_HOLDOUT_START, horizon=14,
                       models=[report["candidate"], report["reference"]])
        table = pd.read_csv(folder / "by_horizon.csv")
        expected = table[(table["model"] == report["candidate"]) & (table["horizon_days"] == 14) & (table["group"] == "answered requests")].iloc[0]
        got = result["models"][report["candidate"]]["answered requests"]
        print(json.dumps(result, indent=1))
        same = got["scored"] == int(expected["scored"]) and abs(got["gap"] - float(expected["gap"])) < 1e-4 and abs(got["brier"] - float(expected["brier"])) < 1e-4
        print(f"rehearsal: matching stored forecasts to cases by keyed hash and scoring them again gives {got['scored']:,} requests and a gap of {got['gap']:+.4f}; "
              f"the rehearsal report says {int(expected['scored']):,} and {float(expected['gap']):+.4f}: {'the same' if same else 'NOT THE SAME'}")
        return 0 if same else 1

    record = holdout.verify_completion()                     # the stored forecasts are the ones the evaluation recorded, unchanged
    folder = holdout.UNLOCK_LOG.parent
    target = folder / RESULT
    if target.exists() and not args.rerun_reason:
        raise SystemExit(f"{target.name} already exists. The check is done once. Another run needs --rerun-reason, which is recorded.")
    data_end = data_cutoff(cases)
    if data_end < DUE:
        raise SystemExit(f"The data end on {data_end:%d %b %Y}. The check is due on {DUE:%d %b %Y}, when the cases opened up to 20 December are 30 days old. "
                         "Looking earlier would score part of the answers and invite a second look.")
    if not os.environ.get("B311_MATCH_SALT") and not (ROOT / "data" / "ops" / "match_salt").exists():
        raise SystemExit("The key behind the stored hashes is missing (data/ops/match_salt or B311_MATCH_SALT). Without it the stored forecasts cannot be matched to cases.")
    salt = (os.environ.get("B311_MATCH_SALT") or (ROOT / "data" / "ops" / "match_salt").read_text(encoding="ascii")).strip().encode("utf-8")
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    released = report["decision"]["release"]
    stored = pd.read_parquet(folder / holdout_file(record))
    result = check(stored, cases, salt, reserved_start=FINAL_HOLDOUT_START, data_end=data_end, horizon=30,
                   models=[report["candidate"], report["reference"], report["no_skill_baseline"]])
    row = result["models"][released]["answered requests"]
    result.update(released_model=released, rule=f"the average 30-day forecast on answered requests is within {LIMIT} of the share that closed",
                  passed=bool(abs(row["gap"]) <= LIMIT), snapshot_id=manifest["snapshot_id"], rerun_reason=args.rerun_reason,
                  stored_forecasts_sha256=hashlib.sha256((folder / holdout_file(record)).read_bytes()).hexdigest(),
                  run_at_utc=pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                  consequence="the 30-day figure stays" if abs(row["gap"]) <= LIMIT else "the 30-day figure is removed from the product")
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0


def holdout_file(record: dict) -> str:
    return next(Path(name).name for name in record["files"] if name.endswith(".parquet"))


if __name__ == "__main__":
    raise SystemExit(main())
