"""Forecast coverage after every service-level restriction is applied.

The final evaluation reported that 90.3% of reserved requests are
"supported". That counts every request whose issue type has enough
history. It was computed before the evaluation's own decision to hold an
issue type back. This script counts again with the decision applied, in
two places:

1. the reserved period, from the statuses the evaluation stored;
2. the most recent four weeks of intake, against the bundle that would be
   released today.

It uses opening times, issue types and statuses only. No outcome is read
and nothing about the evaluation is recomputed.

    python benchmarks/new_system/coverage_after_restrictions.py
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from b311 import holdout
from b311.asof import as_of
from b311.bundle import load_bundle
from b311.config import FINAL_HOLDOUT_START
from b311.dataset import build_cases
from b311.ops.registry import match_keys
from b311.release import build_bundle, data_cutoff
from b311.schema import NEW_SYSTEM
from b311.snapshot import SnapshotStore
from b311.training import fit_recipe


def shares(counts: dict) -> dict:
    total = sum(counts.values())
    return {name: {"requests": int(n), "share": round(n / total, 4)} for name, n in counts.items()} | {"total": int(total)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--snapshot", default="20261222T165551Z", help="the snapshot the final evaluation ran on")
    parser.add_argument("--bundle", type=Path, default=ROOT / "bundles" / "release-candidate", help="where to build the bundle that would be released today")
    args = parser.parse_args(argv)

    record = holdout.verify_completion()
    policy = holdout.release_policy()
    held = sorted(policy["limited_services"])
    folder = holdout.UNLOCK_LOG.parent
    stored = pd.read_parquet(folder / "stored_forecasts.parquet", columns=["match_key", "status"])
    salt = (ROOT / "data" / "ops" / "match_salt").read_text(encoding="ascii").strip().encode("utf-8")

    store = SnapshotStore()
    cases, _ = build_cases(store, args.snapshot, log=lambda _m: None)
    end = data_cutoff(cases)
    new = as_of(cases[cases["source_system"] == NEW_SYSTEM], end).reset_index(drop=True)

    # 1. The reserved period, with the statuses the evaluation stored.
    reserved = new[new["opened_at"] >= FINAL_HOLDOUT_START]
    keyed = pd.DataFrame({"match_key": match_keys(reserved["case_key"], salt).to_numpy(), "service": reserved["service_raw"].astype("object").to_numpy()})
    merged = stored.merge(keyed, on="match_key", how="left", validate="one_to_one")
    if merged["service"].isna().mean() > 0.01:
        raise SystemExit("the stored forecasts could not be matched to cases: is data/ops/match_salt the key that was used?")
    before = merged["status"].value_counts().to_dict()
    held_rows = (merged["status"] == "supported") & merged["service"].isin(held)
    after_status = merged["status"].where(~held_rows, "limited")
    after = after_status.value_counts().to_dict()
    reserved_part = {"requests": int(len(merged)), "before_the_decision": shares(before), "held_back_by_the_decision": {name: int(((merged["service"] == name) & held_rows).sum()) for name in held},
                     "after_the_decision": shares(after)}

    # 2. Today: the last four weeks of intake against the bundle that would be released now.
    trained, info = fit_recipe(policy["released_recipe"], cases, end)
    build_bundle(cases, args.bundle, model_version=f"{policy['released_recipe']}-1", trained=trained, as_of_time=end, policy=policy,
                 provenance={"trained_as_of": info["trained_as_of"], "training": info, "snapshot_id": args.snapshot})
    bundle = load_bundle(args.bundle)
    status_now = {s["name"]: ("limited (held back by the decision)" if s.get("held_back_by_policy") else s["status"]) for s in bundle.options["services"]}
    recent = new[new["opened_at"] >= end - pd.Timedelta(days=28)]
    recent_status = recent["service_raw"].astype("object").map(status_now).fillna("unsupported")
    by_status = recent_status.value_counts().to_dict()
    supported_now = int(by_status.get("supported", 0)); held_now = int(by_status.get("limited (held back by the decision)", 0))
    today = {"data_end": str(end), "requests_in_the_last_28_days": int(len(recent)),
             "issue_types": pd.Series(status_now).value_counts().to_dict(),
             "by_status": shares(by_status),
             "share_with_a_forecast_before_the_decision": round((supported_now + held_now) / len(recent), 4),
             "share_with_a_forecast_after_the_decision": round(supported_now / len(recent), 4),
             "largest_issue_types_without_a_forecast": {name: int(n) for name, n in recent.loc[recent_status != "supported", "service_raw"].astype("object").value_counts().head(8).items()}}

    out = {"what_this_is": "Counts by opening time, issue type and status. No outcome is read. The final evaluation's own results are unchanged.",
           "decision": {"held_back": held, "basis": policy["basis"]}, "final_evaluation_run": record["run_number"],
           "reserved_period": reserved_part, "today": today}
    target = ROOT / "reports" / "final_evaluation_addenda"
    target.mkdir(parents=True, exist_ok=True)
    with open(target / "coverage_after_restrictions.json", "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
