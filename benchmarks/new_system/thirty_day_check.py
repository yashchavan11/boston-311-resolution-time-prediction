"""Check the January follow-up gate without opening any forecast, key or case.

Default and --status read the frozen completion metadata and check whether
a private attempt or a reviewed result already exists. --rehearse uses
invented cases only. The single manual execution requires the exact SHA-256
of the owner's private approval. See docs/product/followup_checks.md.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from b311 import followup
from b311.asof import as_of
from b311.clock import local_to_utc
from b311.closure import NOT_CLOSED, RESOLVED
from b311.config import FINAL_HOLDOUT_START
from b311.followup import DUE, LIMIT
from b311.ops.registry import match_keys
from b311.schema import NEW_SYSTEM
from b311.target import horizon_labels, outcome_frame


def check(stored: pd.DataFrame, cases: pd.DataFrame, salt: bytes, *, reserved_start: pd.Timestamp, data_end: pd.Timestamp, horizon: int, models) -> dict:
    """Development-only comparison helper. Real follow-up has a separate, locked path."""
    if (pd.Timestamp(data_end) > FINAL_HOLDOUT_START or pd.Timestamp(reserved_start) >= FINAL_HOLDOUT_START
            or not (cases["opened_at"] < FINAL_HOLDOUT_START).all()):
        raise RuntimeError("A rehearsal can use only pre-reservation development cases.")
    view = as_of(cases[cases["source_system"] == NEW_SYSTEM], data_end).reset_index(drop=True)
    reserved = view[view["opened_at"] >= reserved_start].reset_index(drop=True)
    keys = match_keys(reserved["case_key"], salt)
    reserved = reserved.loc[keys.isin(stored["match_key"])].reset_index(drop=True)
    labels = horizon_labels(outcome_frame(reserved, data_end).reset_index(drop=True), horizons=(horizon,))
    now = pd.DataFrame({"match_key": match_keys(reserved["case_key"], salt).to_numpy(), "label": labels[f"closed_within_{int(horizon)}d"].to_numpy(dtype="float64")})
    merged = stored.merge(now, on="match_key", how="left", validate="one_to_one", indicator=True)
    found = (merged["_merge"] == "both").to_numpy()
    if not len(stored) or not found.all():
        raise RuntimeError("Missing original cases or mismatched rehearsal key.")
    y = merged["label"].to_numpy(dtype="float64")
    known = found & ~np.isnan(y)
    answered = (merged["status"] == "supported").to_numpy()
    if any(0 < n < 11 for n in (len(stored), known.sum(), (~known).sum(), (known & answered).sum(), (known & ~answered).sum())):
        raise RuntimeError("A rehearsal cohort or complement is too small to report.")
    out = {"horizon_days": int(horizon), "data_end": str(data_end), "stored_forecasts": int(len(stored)), "matched_to_a_case": int(found.sum()),
           "no_longer_in_the_city_file": int((~found).sum()), "old_enough": int(known.sum()), "answered_and_old_enough": int((known & answered).sum()), "models": {}}
    for name in models:
        p = merged[f"{name}__closed_within_{int(horizon)}d"].to_numpy(dtype="float64")
        row = {}
        for group, mask in (("answered requests", known & answered), ("all requests", known)):
            if mask.sum() >= 11 and min(y[mask].sum(), mask.sum() - y[mask].sum()) >= 11:
                row[group] = {"scored": int(mask.sum()), "share_closed": float(y[mask].mean()), "average_forecast": float(p[mask].mean()),
                              "gap": float(p[mask].mean() - y[mask].mean()), "brier": float(np.mean((p[mask] - y[mask]) ** 2))}
        out["models"][name] = row
    return out


def rehearse():
    """Check matching and scoring on a deterministic, balanced toy cohort."""
    key = b"synthetic-only"
    start = pd.Timestamp("2026-08-01")
    opened = pd.Series(pd.date_range(start, periods=64, freq="h"))
    closed = (opened.index % 2) == 0
    cases = pd.DataFrame({"source_system": NEW_SYSTEM, "case_key": [f"fiction-{i}" for i in opened.index],
                          "opened_at": opened, "opened_at_utc": local_to_utc(opened), "is_closed": closed,
                          "closed_at_utc": local_to_utc((opened + pd.Timedelta(days=1)).where(closed)),
                          "closure_class": np.where(closed, RESOLVED, NOT_CLOSED)})
    saved = pd.DataFrame({"match_key": match_keys(cases.case_key, key), "status": "supported", "toy__closed_within_30d": 0.5})
    result = check(saved, cases, key, reserved_start=start, data_end=start + pd.Timedelta(days=40), horizon=30, models=["toy"])
    score = result["models"]["toy"]["answered requests"]
    if score["gap"] != 0 or score["brier"] != 0.25 or score["scored"] != len(cases):
        raise RuntimeError("The invented rehearsal did not reproduce its known answers.")


class _Arguments(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Unsupported arguments. See --help for the permitted modes.\n")


def main(argv=None):
    parser = _Arguments(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="Check completion metadata only (default).")
    mode.add_argument("--rehearse", action="store_true", help="Check only invented data in memory.")
    mode.add_argument("--approved-plan-sha256", help="Execute once under the owner-approved local plan.")
    args = parser.parse_args(argv)
    try:
        if args.rehearse:
            rehearse()
            print("The synthetic rehearsal passed. No reserved data was opened.")
        elif args.approved_plan_sha256 is not None:
            followup.execute(args.approved_plan_sha256)
            print("The one check was recorded privately. Release policy awaits owner review.")
        else:
            facts = followup.status()
            if facts["previous_attempt_or_result"]:
                print("A follow-up attempt or result already exists. Preserve it and do not retry.")
            elif not facts["due_in_boston"]:
                print("The original completion is recorded. The follow-up is not due in Boston.")
            else:
                print("The date has arrived. No follow-up is on record. Approval and data maturity remain to be verified.")
        return 0
    except followup.Refused as error:
        print(str(error), file=sys.stderr)
    except Exception:
        print("Verification failed. Preserve all evidence and review the metadata before any further action.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
