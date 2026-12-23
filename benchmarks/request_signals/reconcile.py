"""Two published numbers that look as if they disagree, set side by side.

1. The final evaluation: on 11,905 reserved requests the released blend
   scores 3.5% better than the reference (one closing curve per service).
2. The next-model research: on 45,827 answered development requests the
   blend scores 0.114986 and a plain counting curve split by service,
   time slot and neighborhood scores 0.115121. That is 0.12%.

They differ in three ways at once: what the blend is compared with, which
requests are scored, and how long the trees are held between refits. This
script takes them apart on development data.

What it does not do
-------------------
It does not read a reserved outcome. The reserved period had its one
evaluation. Its published figures are copied from the frozen result files
(reports/final_evaluation/), never recomputed, and no new comparison is
made on reserved requests. So one cell of the reconciliation stays empty
on purpose: how the blend compares with the stronger counting curve on
the reserved requests is not known and will not be computed.

Tables in reports/request_signals/reconciliation/
-------------------------------------------------
matching_checks.csv       that both development figures are on the same requests, dates, eligibility and weights
ladder.csv                reference -> time slot -> slot and neighborhood -> blend, on answered development requests
paired_by_horizon.csv     blend against the slot-and-neighborhood curve at each horizon, with intervals
paired_by_fold.csv        the same per fold
paired_by_service.csv     the same for every service with 1,000 or more answered requests
mix_adjustment.csv        the blend's development gain over the reference, reweighted to the reserved period's mix of services
summary.json              the numbers quoted in the write-up

Run:  python benchmarks/request_signals/reconcile.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from benchmarks.request_signals import common
from benchmarks.request_signals.common import REFERENCE, RELEASED, SLOT_CURVE, TREES
from benchmarks.request_signals.counting import Replay, brier_at, primary_loss, stack

FOLDER = common.REPORTS / "reconciliation"
PUBLISHED_SLOT_NEIGHBORHOOD = 0.1151210836032162        # reports/next_model/filing_inputs/scores.csv on research/next-model (91a5292)
PUBLISHED_BLEND = 0.11498600779500372                   # reports/experiments/e4_strategies/by_status_and_service_history.csv
PRIMARY = (1, 3, 7)


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    started = time.time()
    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    status_all = common.request_status(prep)
    stored = common.stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[REFERENCE].index.to_numpy()
    cases = prep.cases
    opened = cases["opened_at"].iloc[rows].reset_index(drop=True)
    fold_of = stored[REFERENCE]["fold"].to_numpy()
    service = cases["service_raw"].astype("object").fillna("unknown").iloc[rows].to_numpy()
    status = status_all[rows]

    replay = Replay(prep, rows)
    slot = replay.slot_level()
    neighborhood = replay.column_level("neighborhood", cases["neighborhood"])
    levels = replay.nested([slot, neighborhood], return_all_levels=True)
    curves = {
        "reference": stack(stored[REFERENCE]),
        "time_slot": stack(stored[SLOT_CURVE]),
        "slot_and_neighborhood": levels[2],
        "trees": stack(stored[TREES]),
        "blend": stack(stored[RELEASED]),
    }
    loss = {name: primary_loss(cif, prep, rows) for name, cif in curves.items()}
    known = ~np.isnan(loss["reference"])
    answered = known & (status == "supported")

    # ------------------------------------------------------------------ matched cases, dates, eligibility, weights
    checks = []

    def check(what: str, value, passed: bool) -> None:
        checks.append({"check": what, "value": value, "passed": bool(passed)})
        print(f"  {'ok  ' if passed else 'FAIL'} {what}: {value}", flush=True)

    same_rows = all(np.array_equal(stored[m].index.to_numpy(), rows) for m in (SLOT_CURVE, TREES, RELEASED))
    check("the stored reference, time-slot curve, trees and blend forecast the same requests, in the same order", len(rows), same_rows)
    check("requests forecast in the eight development folds", len(rows), len(rows) == 63012)
    check("of which old enough for a 1-, 3- and 7-day answer (the 7-day cohort)", int(known.sum()), int(known.sum()) == 57721)
    check("of which the product would have answered on the day (status supported)", int(answered.sum()), int(answered.sum()) == 45827)
    check("eligibility uses opening times only: the same status rule gives the published split",
          f"{int((known & (status == 'limited')).sum())} limited, {int((known & (status == 'unsupported')).sum())} unsupported",
          int((known & (status == "limited")).sum()) == 10038 and int((known & (status == "unsupported")).sum()) == 1856)
    check("first and last opening day of a scored answered request", f"{opened[answered].min():%Y-%m-%d} to {opened[answered].max():%Y-%m-%d}",
          opened[answered].max() < FINAL_HOLDOUT_START - pd.Timedelta(days=7) + pd.Timedelta(seconds=1))
    check("no forecast request was opened in the reserved period: last opening day", f"{opened.max():%Y-%m-%d}", opened.max() < FINAL_HOLDOUT_START)
    gap_slot = float(np.abs(levels[1] - curves["time_slot"]).max())
    check("the time-slot curve rebuilt by the replay equals the stored one (largest difference at any point of any curve)", f"{gap_slot:.2e}", gap_slot < 1e-6)
    gap_ref = float(np.abs(levels[0] - curves["reference"]).max())
    check("the service curve rebuilt by the replay equals the stored reference", f"{gap_ref:.2e}", gap_ref < 1e-6)
    gap_blend = float(np.abs((curves["time_slot"] + curves["trees"]) / 2.0 - curves["blend"]).max())
    check("the stored blend is the plain average of the stored time-slot curve and the stored trees", f"{gap_blend:.2e}", gap_blend < 1e-6)
    got_sn = float(loss["slot_and_neighborhood"][answered].mean())
    check("slot-and-neighborhood curve, answered requests: this script against the published 0.115121", f"{got_sn:.12f}",
          abs(got_sn - PUBLISHED_SLOT_NEIGHBORHOOD) < 1e-9)
    got_blend = float(loss["blend"][answered].mean())
    check("blend, answered requests: this script against the published 0.114986", f"{got_blend:.12f}", abs(got_blend - PUBLISHED_BLEND) < 1e-9)
    weights_note = "every request counts once; each request's loss is the plain mean of its 1-, 3- and 7-day squared gaps"
    manual = float(np.mean([np.nanmean(brier_at(curves["blend"], prep, rows, h)[answered]) for h in PRIMARY]))
    check(f"weights: {weights_note}", f"{manual:.12f}", abs(manual - got_blend) < 1e-12)
    common.write(pd.DataFrame(checks), FOLDER, "matching_checks")
    if not all(c["passed"] for c in checks):
        raise SystemExit("a matching check failed: the two figures are not on the same footing, so no paired difference is computed")

    # ------------------------------------------------------------------ the ladder on answered development requests
    opened_answered = opened[answered].reset_index(drop=True)
    folds = [f.name for f in make_folds()]

    def versus(a: str, b: str, mask: np.ndarray) -> dict:
        out = common.paired(loss[a][mask], loss[b][mask], opened[mask].reset_index(drop=True))
        base = float(loss[b][mask].mean())
        better = sum(1 for f in folds if (mask & (fold_of == f)).any() and loss[a][mask & (fold_of == f)].mean() < loss[b][mask & (fold_of == f)].mean())
        return {"difference": out["difference"], "ci_low": out["ci_low"], "ci_high": out["ci_high"], "difference_pct": 100 * out["difference"] / base,
                "ci_low_pct": 100 * out["ci_low"] / base, "ci_high_pct": 100 * out["ci_high"] / base, "folds_better": better, "weeks": out["n_blocks"]}

    ladder = []
    for name in ("reference", "time_slot", "slot_and_neighborhood", "trees", "blend"):
        row = {"model": name, "requests": int(answered.sum()), "primary_metric": float(loss[name][answered].mean())}
        for other in ("reference", "slot_and_neighborhood"):
            if other != name:
                row.update({f"vs_{other}_{k}": v for k, v in versus(name, other, answered).items() if k in ("difference", "ci_low", "ci_high", "difference_pct", "folds_better")})
        ladder.append(row)
    ladder = pd.DataFrame(ladder)
    common.write(ladder, FOLDER, "ladder")
    print(ladder.to_string(index=False), flush=True)

    # ------------------------------------------------------------------ blend against the stronger counting curve
    by_horizon = []
    groups = (("answered requests", status == "supported"), ("all requests", np.ones(len(rows), dtype=bool)), ("requests not answered", status != "supported"))
    for group_name, in_group in groups:
        mask = known & in_group
        r = versus("blend", "slot_and_neighborhood", mask)
        by_horizon.append({"requests_group": group_name, "horizon": "mean of 1, 3 and 7 days", "cohort": "old enough for a 7-day answer",
                           "requests": int(mask.sum()), "slot_and_neighborhood": float(loss["slot_and_neighborhood"][mask].mean()),
                           "blend": float(loss["blend"][mask].mean()), **{k: v for k, v in r.items() if k != "folds_better"}})
        for h in (1 / 6, 1 / 3, 1, 3, 7, 14, 30):
            a = brier_at(curves["blend"], prep, rows, h); b = brier_at(curves["slot_and_neighborhood"], prep, rows, h)
            m = in_group & ~np.isnan(a)                               # each horizon on the requests old enough for it
            out = common.paired(a[m], b[m], opened[m].reset_index(drop=True))
            label = f"{int(round(h * 24))} hours" if h < 1 else f"{int(h)} days"
            by_horizon.append({"requests_group": group_name, "horizon": label, "cohort": "old enough for this horizon", "requests": int(m.sum()),
                               "slot_and_neighborhood": float(b[m].mean()), "blend": float(a[m].mean()), "difference": out["difference"],
                               "ci_low": out["ci_low"], "ci_high": out["ci_high"], "difference_pct": 100 * out["difference"] / float(b[m].mean()),
                               "ci_low_pct": 100 * out["ci_low"] / float(b[m].mean()), "ci_high_pct": 100 * out["ci_high"] / float(b[m].mean()),
                               "weeks": out["n_blocks"]})
    by_horizon = pd.DataFrame(by_horizon)
    common.write(by_horizon, FOLDER, "paired_by_horizon")
    print(by_horizon.to_string(index=False), flush=True)

    by_fold = []
    for f in folds:
        m = answered & (fold_of == f)
        if m.any():
            by_fold.append({"fold": f, "requests": int(m.sum()), "reference": float(loss["reference"][m].mean()),
                            "slot_and_neighborhood": float(loss["slot_and_neighborhood"][m].mean()), "blend": float(loss["blend"][m].mean()),
                            "blend_minus_slot_and_neighborhood": float(loss["blend"][m].mean() - loss["slot_and_neighborhood"][m].mean()),
                            "blend_minus_reference": float(loss["blend"][m].mean() - loss["reference"][m].mean())})
    by_fold = pd.DataFrame(by_fold)
    common.write(by_fold, FOLDER, "paired_by_fold")

    by_service = []
    for name, count in pd.Series(service[answered]).value_counts().items():
        if count < 1000:
            continue
        m = answered & (service == name)
        r = versus("blend", "slot_and_neighborhood", m); q = versus("blend", "reference", m)
        by_service.append({"service": name, "answered_requests": int(count), "reference": float(loss["reference"][m].mean()),
                           "slot_and_neighborhood": float(loss["slot_and_neighborhood"][m].mean()), "blend": float(loss["blend"][m].mean()),
                           "blend_vs_slot_and_neighborhood_pct": r["difference_pct"], "ci_low_pct": r["ci_low_pct"], "ci_high_pct": r["ci_high_pct"],
                           "blend_vs_reference_pct": q["difference_pct"]})
    by_service = pd.DataFrame(by_service)
    common.write(by_service, FOLDER, "paired_by_service")

    # ------------------------------------------------------------------ the reserved period's mix of services, applied to development gains
    # Counts of answered reserved requests by service are published in the frozen result file. Only those counts are read.
    frozen = pd.read_csv(ROOT / "reports" / "final_evaluation" / "by_service.csv")
    reserved_mix = frozen[frozen["model"] == RELEASED].set_index("service")["answered_requests"].astype("float64")
    summary_frozen = json.loads((ROOT / "reports" / "final_evaluation" / "summary.json").read_text())["summary"]
    reserved_blend = float(summary_frozen[RELEASED]["primary_answered"]); reserved_reference = float(summary_frozen[REFERENCE]["primary_answered"])
    # Per-service development scores. A service counts with every development request old enough for a 7-day answer and opened once it had
    # 100 cases of 7-day support, which is the support rule without its month-old requirement. The requirement kept Illegal Parking out of
    # "answered" for most of development, and it is a third of the reserved requests, so leaving it out would hide the thing being measured.
    seven_day_support = prep.features["svc_n_7d"].iloc[rows].to_numpy()
    usable = known & (seven_day_support >= 100)
    mix_rows = []
    for name, n_reserved in reserved_mix.items():
        m = usable & (service == name)
        if m.sum() < 100:
            continue
        mix_rows.append({"service": name, "reserved_answered_requests": int(n_reserved), "development_requests_used": int(m.sum()),
                         "development_answered_requests": int((answered & (service == name)).sum()),
                         "reference": float(loss["reference"][m].mean()), "slot_and_neighborhood": float(loss["slot_and_neighborhood"][m].mean()),
                         "blend": float(loss["blend"][m].mean())})
    mix = pd.DataFrame(mix_rows)
    covered = float(mix["reserved_answered_requests"].sum() / reserved_mix.sum())
    w_reserved = mix["reserved_answered_requests"] / mix["reserved_answered_requests"].sum()
    w_dev = mix["development_answered_requests"] / mix["development_answered_requests"].sum()
    adjusted = {name: float((w_reserved * mix[name]).sum()) for name in ("reference", "slot_and_neighborhood", "blend")}
    own_mix = {name: float((w_dev * mix[name]).sum()) for name in ("reference", "slot_and_neighborhood", "blend")}
    mix["share_of_reserved_answered"] = (mix["reserved_answered_requests"] / reserved_mix.sum()).round(4)
    mix["share_of_development_answered"] = (mix["development_answered_requests"] / int(answered.sum())).round(4)
    common.write(mix, FOLDER, "mix_adjustment")

    summary = {
        "reserved_period_published": {"requests": 11905, "reference": reserved_reference, "blend": reserved_blend,
                                      "blend_vs_reference_pct": 100 * (reserved_blend - reserved_reference) / reserved_reference,
                                      "note": "copied from reports/final_evaluation/summary.json; not recomputed, and no other comparison is made on reserved requests"},
        "development_answered": {"requests": int(answered.sum()),
                                 "reference": float(loss["reference"][answered].mean()), "time_slot": float(loss["time_slot"][answered].mean()),
                                 "slot_and_neighborhood": got_sn, "trees": float(loss["trees"][answered].mean()), "blend": got_blend,
                                 "blend_vs_reference": versus("blend", "reference", answered),
                                 "blend_vs_slot_and_neighborhood": versus("blend", "slot_and_neighborhood", answered),
                                 "slot_and_neighborhood_vs_reference": versus("slot_and_neighborhood", "reference", answered)},
        "development_scores_at_the_reserved_mix_of_services": {
            "share_of_reserved_answered_requests_covered": covered, **adjusted,
            "blend_vs_reference_pct": 100 * (adjusted["blend"] - adjusted["reference"]) / adjusted["reference"],
            "slot_and_neighborhood_vs_reference_pct": 100 * (adjusted["slot_and_neighborhood"] - adjusted["reference"]) / adjusted["reference"],
            "blend_vs_slot_and_neighborhood_pct": 100 * (adjusted["blend"] - adjusted["slot_and_neighborhood"]) / adjusted["slot_and_neighborhood"]},
        "development_scores_at_the_development_mix_same_services": {
            **own_mix, "blend_vs_reference_pct": 100 * (own_mix["blend"] - own_mix["reference"]) / own_mix["reference"]},
        "illegal_parking_share": {"reserved_answered": float(reserved_mix.get("Illegal Parking", 0.0) / reserved_mix.sum()),
                                  "development_answered": float((answered & (service == "Illegal Parking")).sum() / answered.sum())},
    }
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1, default=float), flush=True)
    common.record_run("reconcile", prep.snapshot, {"primary_horizons": list(PRIMARY), "resamples": 2000, "blocks": "calendar weeks"},
                      {"development_answered": {k: summary["development_answered"][k] for k in ("reference", "time_slot", "slot_and_neighborhood", "trees", "blend")},
                       "blend_vs_slot_and_neighborhood_pct": summary["development_answered"]["blend_vs_slot_and_neighborhood"]["difference_pct"],
                       "mix_adjusted_blend_vs_reference_pct": summary["development_scores_at_the_reserved_mix_of_services"]["blend_vs_reference_pct"]},
                      time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
