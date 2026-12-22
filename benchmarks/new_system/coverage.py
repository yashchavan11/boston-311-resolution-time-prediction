"""Product coverage: what share of requests would get an answer?

Coverage is measured on *intake*: every case counts once, at the moment it
was opened, and is classified by what the product would have known then
(the support of its service at its own information cutoff). Only opening
times are used, so the table can include the reserved holdout period
without touching any outcome.

Three ways of drawing the line are compared:

tiers at the snapshot   the audit's provisional tiers, fixed at the end of
                        development (established / developing / new / sparse)
support rule            at least 100 recent cases watched long enough for each
                        of the 1-, 3- and 7-day questions, and 30 cases a month old
support rule, no month  the same without the month-old requirement

Run:  python benchmarks/new_system/coverage.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import (
    DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES, TIER_RULES,
)
from b311.dataset import build_cases
from b311.experiments import REPORTS, make_folds
from b311.features import daily_cutoffs, information_cutoff, support_status, support_table

TAG = "coverage"


def main() -> int:
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    cases, _ = build_cases(snapshot_id=DEVELOPMENT_SNAPSHOT, sources=["new_system"], log=lambda _m: None)
    # Opening times and service names only from here on.
    intake = cases[["case_id", "opened_at", "service_raw"]].copy()
    intake["service"] = intake["service_raw"].astype("object").fillna("unknown")
    last_event = intake["opened_at"].max()
    cutoffs = daily_cutoffs(intake["opened_at"].min(), last_event)
    support = support_table(intake.rename(columns={"service": "service_raw_"}).assign(service_raw=intake["service"]), cutoffs)
    cutoff = information_cutoff(intake["opened_at"])
    cutoff = cutoff.where(cutoff >= cutoffs.min(), cutoffs.min())
    picked = support.reindex(pd.MultiIndex.from_arrays([cutoff, intake["service"]])).fillna(0.0)
    picked.index = intake.index
    intake["status"] = support_status(picked, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=SUPPORT_MONTH_OLD_CASES).to_numpy()
    intake["status_no_month_rule"] = support_status(picked, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, month_old_cases=0).to_numpy()
    for h in (1, 3, 7, 14, 30):
        intake[f"horizon_{h}d_answered"] = (intake["status"] == "supported") & (picked[f"n_{h}d"].to_numpy() >= SUPPORT_FULL_CASES)

    # The audit's tiers, fixed at the end of development (counts and history as of the holdout start).
    dev = intake[intake["opened_at"] < FINAL_HOLDOUT_START]
    tier = {}
    for service, group in dev.groupby("service"):
        weekly = group.set_index("opened_at").resample("W-SUN")["case_id"].size(); steady = weekly[weekly >= 10]
        start = max(steady.index[0] - pd.Timedelta(days=6), group["opened_at"].min().normalize()) if len(steady) else None
        days = (FINAL_HOLDOUT_START - start).days if start is not None else 0
        tier[service] = next((name for name, n, d in TIER_RULES if len(group) >= n and days >= d), "sparse")
    intake["tier_at_snapshot"] = intake["service"].map(tier).fillna("not seen before the holdout")

    holdout = intake[intake["opened_at"] >= FINAL_HOLDOUT_START]
    rep = REPORTS / TAG; rep.mkdir(parents=True, exist_ok=True)

    print(f"new-system cases {len(intake):,}; opened on or after {FINAL_HOLDOUT_START:%d %b %Y}: {len(holdout):,} (intake counts only)\n")
    by_tier = pd.DataFrame({
        "services": dev.groupby(dev["service"].map(tier))["service"].nunique(),
        "all_cases": intake.groupby("tier_at_snapshot").size(),
        "recent_intake": holdout.groupby("tier_at_snapshot").size(),
    }).fillna(0).astype(int)
    by_tier["share_of_all_cases_pct"] = (100 * by_tier["all_cases"] / by_tier["all_cases"].sum()).round(1)
    by_tier["share_of_recent_intake_pct"] = (100 * by_tier["recent_intake"] / by_tier["recent_intake"].sum()).round(1)
    print("A. The audit's provisional tiers: share of all cases versus share of recent intake")
    print(by_tier.to_string())
    est = by_tier.loc["established"]; devp = by_tier.loc["developing"]
    print(f"   established: {est.recent_intake:,} of {len(holdout):,} recent requests = {100 * est.recent_intake / len(holdout):.1f}% "
          f"(but {est.share_of_all_cases_pct}% of all cases); with developing: {100 * (est.recent_intake + devp.recent_intake) / len(holdout):.1f}%")
    top = holdout["service"].value_counts().head(8)
    print("   largest services in recent intake:", {k: f"{v:,} ({100 * v / len(holdout):.1f}%)" for k, v in top.items()})
    by_tier.to_csv(rep / "tiers_all_cases_vs_recent_intake.csv")

    print("\nB. Coverage of recent intake (opened on or after the holdout start) under each rule")
    rows = []
    for label, column in (("support rule", "status"), ("support rule without the month-old requirement", "status_no_month_rule")):
        share = holdout[column].value_counts(normalize=True).reindex(["supported", "limited", "unsupported"]).fillna(0) * 100
        rows.append({"rule": label, **{k: round(v, 1) for k, v in share.items()}})
    rows.append({"rule": "audit tiers: established only", "supported": round(100 * est.recent_intake / len(holdout), 1)})
    rows.append({"rule": "audit tiers: established + developing", "supported": round(100 * (est.recent_intake + devp.recent_intake) / len(holdout), 1)})
    coverage = pd.DataFrame(rows); print(coverage.to_string(index=False)); coverage.to_csv(rep / "recent_intake_coverage_by_rule.csv", index=False)
    per_h = {f"{h}d": round(100 * float(holdout[f"horizon_{h}d_answered"].mean()), 1) for h in (1, 3, 7, 14, 30)}
    print("   share of recent requests answered at each horizon (support rule):", per_h)

    print("\nC. Where the uncovered recent intake is (support rule)")
    gap = holdout[holdout["status"] != "supported"].groupby(["service", "status"]).size().rename("requests").reset_index().sort_values("requests", ascending=False)
    gap["share_of_recent_intake_pct"] = (100 * gap["requests"] / len(holdout)).round(2)
    print(gap.head(15).to_string(index=False)); gap.to_csv(rep / "recent_intake_not_covered.csv", index=False)

    print("\nD. Coverage by week of opening (support rule), all new-system history")
    weekly = intake.assign(week=intake["opened_at"].dt.to_period("W-SUN").dt.start_time.dt.date)
    w = weekly.groupby("week").agg(requests=("status", "size"), supported_pct=("status", lambda s: round(100 * (s == "supported").mean(), 1)),
                                   limited_pct=("status", lambda s: round(100 * (s == "limited").mean(), 1)),
                                   unsupported_pct=("status", lambda s: round(100 * (s == "unsupported").mean(), 1)))
    w.to_csv(rep / "coverage_by_week.csv")
    print(w[w.index >= pd.Timestamp("2026-06-01").date()].to_string())

    print("\nE. Coverage in each development fold's test window (support rule)")
    frows = []
    for fold in make_folds():
        part = intake[(intake["opened_at"] >= fold.train_cutoff) & (intake["opened_at"] < fold.test_end)]
        frows.append({"fold": fold.name, "requests": len(part), **{f"{k}_pct": round(100 * float((part["status"] == k).mean()), 1) for k in ("supported", "limited", "unsupported")}})
    ftab = pd.DataFrame(frows); print(ftab.to_string(index=False)); ftab.to_csv(rep / "coverage_by_fold.csv", index=False)

    summary = {
        "snapshot_id": DEVELOPMENT_SNAPSHOT, "recent_intake_cases": int(len(holdout)), "recent_intake_from": str(FINAL_HOLDOUT_START),
        "tiers": {k: {"all_cases_pct": float(v.share_of_all_cases_pct), "recent_intake": int(v.recent_intake), "recent_intake_pct": float(v.share_of_recent_intake_pct)} for k, v in by_tier.iterrows()},
        "support_rule": {"full_cases": SUPPORT_FULL_CASES, "minimum_cases": SUPPORT_MIN_CASES, "month_old_cases": SUPPORT_MONTH_OLD_CASES},
        "recent_intake_status_pct": {k: round(100 * float((holdout["status"] == k).mean()), 2) for k in ("supported", "limited", "unsupported")},
        "recent_intake_answered_by_horizon_pct": per_h,
        "uses": "opening times and service names only; no closure or duration was read",
    }
    (rep / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
