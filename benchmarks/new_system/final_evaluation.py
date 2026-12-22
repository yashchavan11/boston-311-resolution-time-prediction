"""The single final evaluation on the reserved cases.

Plan, cohorts, measures and pass/fail criteria: docs/product/evaluation_plan.md,
committed before any reserved outcome was read. This script applies that
plan and nothing else. It is the only code that reads the outcome of a
case opened on or after 23 November 2026.

What it does
------------
1. Fits the candidate once, on what was known at the start of the reserved
   period, and holds it fixed.
2. Replays the service through the reserved period: for every daily data
   cutoff it builds the bundle the service would have held, and forecasts
   the requests that arrived on it. This is the code path the product
   runs (``b311.release`` and ``b311.serving.predictor``), so the support
   rule, the staleness rule and the model are exercised together.
3. Does the same for the reference (one closing curve per service) and for
   the no-skill baseline (one curve for everything).
4. Scores each horizon on its own calendar cohort and applies criteria
   R1 to R6.
5. Stores every forecast, including the 30-day ones that cannot be scored
   yet, and records the file's hash.

Running it
----------
  --rehearse    run the whole procedure on development data only, with a
                pretend reserved period. Reads no reserved outcome.
  --unlock      the real thing. Refuses to run twice (--rerun-reason to
                override, recorded), and refuses uncommitted code.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.asof import as_of
from b311.config import FINAL_HOLDOUT_START, HEADLINE_HORIZONS, HORIZON_DAYS
from b311.dataset import build_cases
from b311.holdout import UNLOCK_LOG
from b311.evaluate import ece, interval_scores
from b311.ops.pipeline import Snapshot, replay_forecasts
from b311.ops.registry import match_keys
from b311.recipes import RECIPES
from b311.release import data_cutoff
from b311.schema import NEW_SYSTEM
from b311.snapshot import SnapshotStore
from b311.stats import paired_block_bootstrap
from b311.target import horizon_labels, outcome_frame
from b311.training import fit_recipe

REFERENCE, NO_SKILL = "service_curve_daily", "overall_curve"
LIMITS = {"R1_gain_over_no_skill": 0.20, "R2_tolerance_vs_reference": 0.02, "R3_average_gap": 0.05, "R3_calibration_gap": 0.06, "R4_range": 0.06,
          "R5_service_gap": 0.10, "R5_service_min_requests": 200, "R5_share_in_failing_services": 0.25, "R6_supported_share": 0.85, "fourteen_day_gap": 0.05}


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes_to_tracked_files": bool(run("status", "--porcelain", "--untracked-files=no"))}


def per_case_loss(table: pd.DataFrame, labels: pd.DataFrame, horizons) -> np.ndarray:
    return np.mean([(table[f"closed_within_{int(h)}d"].to_numpy(dtype="float64") - labels[f"closed_within_{int(h)}d"].to_numpy(dtype="float64")) ** 2 for h in horizons], axis=0)


def evaluate(cases: pd.DataFrame, *, candidate: str, reserved_start: pd.Timestamp, data_end: pd.Timestamp, scratch: Path, salt: bytes, log=print) -> dict:
    """Everything in the plan, for one reserved period. ``cases`` must already be cut at ``data_end``."""
    started = time.time()
    view = as_of(cases[cases["source_system"] == NEW_SYSTEM], data_end).reset_index(drop=True)
    reserved = view[view["opened_at"] >= reserved_start].reset_index(drop=True)
    outcomes = outcome_frame(reserved, data_end).reset_index(drop=True)
    labels = horizon_labels(outcomes)
    requests = pd.DataFrame({"match_key": match_keys(reserved["case_key"], salt).to_numpy(),
                             "service": reserved["service_raw"].astype("object").where(reserved["service_raw"].notna(), "unknown").to_numpy(),
                             "neighborhood": reserved["neighborhood"].astype("object").where(reserved["neighborhood"].notna(), None).to_numpy(),
                             "opened_at": reserved["opened_at"].to_numpy()})
    log(f"reserved period {reserved_start} to {data_end}: {len(reserved):,} requests")

    snapshot = Snapshot("evaluation", "", pd.Timestamp(data_end), cases)
    models = {}
    names = [candidate] if candidate == REFERENCE else [candidate, REFERENCE]
    for name in names + [NO_SKILL]:
        trained, info = (None, None)
        if RECIPES[name].needs_legacy:
            trained, info = fit_recipe(name, cases, reserved_start)             # fitted once, on what was known when the period began
            log(f"  {name}: trained parts fitted as of {reserved_start} in {info['fit_seconds']}s")
        table = replay_forecasts(snapshot, requests, trained=trained, recipe=None if trained is not None else name, scratch=scratch, with_curves=True, ignore_support=True)
        table = requests[["match_key"]].merge(table, on="match_key", how="left", validate="one_to_one")
        models[name] = {"table": table, "training": info}
        log(f"  {name}: {len(table):,} forecasts replayed")
    status = models[REFERENCE]["table"]["status"].to_numpy()
    for name in models:
        if not (models[name]["table"]["status"].to_numpy() == status).all():
            raise RuntimeError("the support rule gave different answers under different recipes")
    answered = status == "supported"
    day = pd.to_datetime(requests["opened_at"]).dt.strftime("%Y-%m-%d").to_numpy()

    cohorts = {int(h): {"requests": int(labels[f"closed_within_{int(h)}d"].notna().sum()), "answered": int((labels[f"closed_within_{int(h)}d"].notna().to_numpy() & answered).sum()),
                        "opening_days": int(pd.Series(day)[labels[f"closed_within_{int(h)}d"].notna().to_numpy()].nunique())} for h in HORIZON_DAYS}
    seven = labels[[f"closed_within_{int(h)}d" for h in HEADLINE_HORIZONS]].notna().all(axis=1).to_numpy()

    by_horizon, summary = [], {}
    for name, entry in models.items():
        table = entry["table"]
        loss = per_case_loss(table, labels, HEADLINE_HORIZONS)
        entry["loss"] = loss
        summary[name] = {"primary_all_requests": float(loss[seven].mean()), "primary_answered": float(loss[seven & answered].mean()),
                         "requests_scored": int(seven.sum()), "answered_scored": int((seven & answered).sum())}
        for h in HORIZON_DAYS:
            y = labels[f"closed_within_{int(h)}d"].to_numpy(dtype="float64"); p = table[f"closed_within_{int(h)}d"].to_numpy(dtype="float64")
            for group, mask in (("all requests", ~np.isnan(y)), ("answered requests", ~np.isnan(y) & answered)):
                row = {"model": name, "horizon_days": int(h), "group": group, "scored": int(mask.sum())}
                if mask.sum():
                    row.update(share_closed=float(y[mask].mean()), average_forecast=float(p[mask].mean()), gap=float(p[mask].mean() - y[mask].mean()),
                               brier=float(np.mean((p[mask] - y[mask]) ** 2)), calibration_gap=float(ece(p[mask], y[mask])))
                by_horizon.append(row)
        cif = np.vstack(table.loc[seven & answered, "cif"].to_numpy())
        ranges = interval_scores(cif, outcomes[seven & answered].reset_index(drop=True), 7.0)
        summary[name]["range_coverage"] = float(ranges["coverage"]); summary[name]["range_claimed"] = float(ranges["promised_coverage"])
        summary[name]["range_mean_width_days"] = float(ranges["mean_width_days"])
    by_horizon = pd.DataFrame(by_horizon)

    def by_service(name):
        y = labels["closed_within_7d"].to_numpy(dtype="float64"); p = models[name]["table"]["closed_within_7d"].to_numpy(dtype="float64")
        mask = ~np.isnan(y) & answered
        frame = pd.DataFrame({"service": requests["service"].to_numpy()[mask], "y": y[mask], "p": p[mask]})
        out = frame.groupby("service").agg(answered_requests=("y", "size"), share_closed=("y", "mean"), average_forecast=("p", "mean")).reset_index()
        out["gap"] = out["average_forecast"] - out["share_closed"]
        out.insert(0, "model", name)
        return out.sort_values("answered_requests", ascending=False)
    services = pd.concat([by_service(name) for name in names], ignore_index=True)

    def criteria(name):
        s = summary[name]
        h = by_horizon[(by_horizon["model"] == name) & (by_horizon["group"] == "answered requests")].set_index("horizon_days")
        big = services[(services["model"] == name) & (services["answered_requests"] >= LIMITS["R5_service_min_requests"])]
        failing = big[big["gap"].abs() > LIMITS["R5_service_gap"]]
        gain = 1.0 - s["primary_answered"] / summary[NO_SKILL]["primary_answered"]
        worst_gap = float(h.loc[list(HEADLINE_HORIZONS), "gap"].abs().max()); worst_cal = float(h.loc[list(HEADLINE_HORIZONS), "calibration_gap"].max())
        share_failing = float(failing["answered_requests"].sum() / max(int((seven & answered).sum()), 1))
        out = {
            "R1": {"value": round(gain, 4), "limit": f">= {LIMITS['R1_gain_over_no_skill']}", "passed": bool(gain >= LIMITS["R1_gain_over_no_skill"])},
            "R3": {"value": {"largest_average_gap": round(worst_gap, 4), "largest_calibration_gap": round(worst_cal, 4)},
                   "limit": f"<= {LIMITS['R3_average_gap']} and <= {LIMITS['R3_calibration_gap']}",
                   "passed": bool(worst_gap <= LIMITS["R3_average_gap"] and worst_cal <= LIMITS["R3_calibration_gap"])},
            "R4": {"value": round(s["range_coverage"] - s["range_claimed"], 4), "limit": f"within {LIMITS['R4_range']}",
                   "passed": bool(abs(s["range_coverage"] - s["range_claimed"]) <= LIMITS["R4_range"])},
            "R5": {"value": {"services_checked": int(len(big)), "largest_gap": round(float(big["gap"].abs().max()), 4) if len(big) else None,
                             "services_over_limit": failing["service"].tolist(), "share_of_answered_requests_in_them": round(share_failing, 4)},
                   "limit": f"<= {LIMITS['R5_service_gap']} per service", "passed": bool(len(failing) == 0),
                   "blocks_release": bool(share_failing > LIMITS["R5_share_in_failing_services"])},
            "R6": {"value": round(float(answered.mean()), 4), "limit": f">= {LIMITS['R6_supported_share']}", "passed": bool(answered.mean() >= LIMITS["R6_supported_share"])},
        }
        if 14 in h.index and h.loc[14, "scored"] > 0:
            out["fourteen_day_check"] = {"value": round(float(h.loc[14, "gap"]), 4), "limit": f"within {LIMITS['fourteen_day_gap']}", "scored": int(h.loc[14, "scored"]),
                                         "passed": bool(abs(h.loc[14, "gap"]) <= LIMITS["fourteen_day_gap"])}
        return out

    results = {name: criteria(name) for name in names}
    comparison = None
    if candidate != REFERENCE:
        mask = seven & answered
        boot = paired_block_bootstrap(models[candidate]["loss"][mask], models[REFERENCE]["loss"][mask], day[mask], n_resamples=2000, seed=1)
        relative = boot["difference"] / summary[REFERENCE]["primary_answered"]
        comparison = {"difference": boot["difference"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"], "relative": relative, "opening_days": boot["n_blocks"],
                      "note": "resampled over opening days, which are not fully independent, so the interval is somewhat too narrow"}
        results[candidate]["R2"] = {"value": {"relative_difference": round(relative, 4), "interval": [round(boot["ci_low"], 5), round(boot["ci_high"], 5)]},
                                    "limit": f"not worse by more than {LIMITS['R2_tolerance_vs_reference']} and interval not entirely above zero",
                                    "passed": bool(relative <= LIMITS["R2_tolerance_vs_reference"] and boot["ci_low"] <= 0)}

    def releasable(name, need_r2):
        r = results[name]
        core = r["R1"]["passed"] and r["R3"]["passed"] and r["R4"]["passed"] and r["R6"]["passed"] and not r["R5"]["blocks_release"]
        return bool(core and (r.get("R2", {"passed": True})["passed"] if need_r2 else True))

    if releasable(candidate, need_r2=True):
        decision = {"release": candidate, "why": "the candidate meets every release criterion"}
    elif candidate != REFERENCE and releasable(REFERENCE, need_r2=False):
        decision = {"release": REFERENCE, "why": "the candidate did not meet the criteria and the reference does"}
    else:
        decision = {"release": None, "why": "neither model meets the criteria: recorded history is shown without a forecast"}
    released = decision["release"]
    if released:
        decision["services_released_as_limited"] = results[released]["R5"]["value"]["services_over_limit"]
        fourteen = results[released].get("fourteen_day_check")
        decision["show_14_and_30_day_figures"] = bool(fourteen["passed"]) if fourteen else False

    stored = requests[["match_key", "service", "neighborhood", "opened_at"]].copy()
    stored["status"] = status
    for name in names:
        for h in HORIZON_DAYS:
            stored[f"{name}__closed_within_{int(h)}d"] = models[name]["table"][f"closed_within_{int(h)}d"].to_numpy()
    return {"summary": summary, "cohorts": cohorts, "by_horizon": by_horizon, "by_service": services, "criteria": results, "comparison": comparison, "decision": decision,
            "stored_forecasts": stored, "status_counts": {str(k): int(v) for k, v in pd.Series(status).value_counts().items()},
            "training": {name: models[name]["training"] for name in names}, "seconds": round(time.time() - started, 1)}


def write_report(result: dict, folder: Path, forecasts_folder: Path, header: dict) -> dict:
    folder.mkdir(parents=True, exist_ok=True); forecasts_folder.mkdir(parents=True, exist_ok=True)
    forecasts_path = forecasts_folder / "stored_forecasts.parquet"
    result["stored_forecasts"].to_parquet(forecasts_path, index=False)
    digest = hashlib.sha256(forecasts_path.read_bytes()).hexdigest()
    result["by_horizon"].round(5).to_csv(folder / "by_horizon.csv", index=False)
    result["by_service"].round(5).to_csv(folder / "by_service.csv", index=False)
    report = {**header, "cohorts": result["cohorts"], "requests_by_status": result["status_counts"], "summary": result["summary"], "criteria": result["criteria"],
              "candidate_against_reference": result["comparison"], "decision": result["decision"], "limits": LIMITS, "training": result["training"],
              "stored_forecasts": {"file": forecasts_path.name, "sha256": digest, "rows": int(len(result["stored_forecasts"])),
                                   "note": "kept outside Git; cases are identified by a keyed hash, not by case number"},
              "seconds": result["seconds"]}
    (folder / "summary.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True, choices=sorted(RECIPES))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--unlock", action="store_true")
    parser.add_argument("--snapshot", help="snapshot id (default: the latest verified snapshot)")
    parser.add_argument("--rehearsal-start", default="2026-10-26", help="pretend start of the reserved period for a rehearsal")
    parser.add_argument("--rerun-reason")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

    store = SnapshotStore(); manifest = store.load_manifest(args.snapshot)
    cases, build = build_cases(store, manifest["snapshot_id"], log=lambda _m: None)
    code = git_state()
    header = {"candidate": args.candidate, "reference": REFERENCE, "no_skill_baseline": NO_SKILL, "snapshot_id": manifest["snapshot_id"],
              "snapshot_content_hash": manifest["content_hash"], "records_hash": build["records_hash"], "code": code,
              "run_at_utc": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}
    scratch = ROOT / "outputs" / "final_evaluation" / ".scratch"
    shutil.rmtree(scratch, ignore_errors=True); scratch.mkdir(parents=True)

    if args.rehearse:
        # Development data only: everything recorded on or after the real reserved period is hidden first.
        cases = pd.concat([as_of(cases[cases["source_system"] == system], FINAL_HOLDOUT_START) for system in cases["source_system"].unique()], ignore_index=True)
        header.update(mode="rehearsal on development data", reserved_start=args.rehearsal_start, data_end=str(FINAL_HOLDOUT_START))
        result = evaluate(cases, candidate=args.candidate, reserved_start=pd.Timestamp(args.rehearsal_start), data_end=FINAL_HOLDOUT_START, scratch=scratch, salt=b"rehearsal")
        report = write_report(result, ROOT / "reports" / "final_evaluation_rehearsal", ROOT / "outputs" / "final_evaluation_rehearsal", header)
    else:
        log_path = UNLOCK_LOG   # the same file the command-line lock looks for (b311/holdout.py)
        earlier = log_path.read_text(encoding="utf-8").splitlines() if log_path.exists() else []
        if earlier and not args.rerun_reason:
            raise SystemExit("The reserved outcomes have already been read once. A second run needs --rerun-reason, which is recorded.")
        if code["uncommitted_changes_to_tracked_files"]:
            raise SystemExit("Tracked files have uncommitted changes. Commit first, so the evaluation can be tied to a code version.")
        salt_path = ROOT / "data" / "ops" / "match_salt"
        if not salt_path.exists():
            salt_path.parent.mkdir(parents=True, exist_ok=True)
            import secrets
            salt_path.write_bytes(secrets.token_bytes(32))
        end = data_cutoff(cases)
        header.update(mode="final evaluation", reserved_start=str(FINAL_HOLDOUT_START), data_end=str(end))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps({**header, "run_number": len(earlier) + 1, "rerun_reason": args.rerun_reason}) + "\n")
        result = evaluate(cases, candidate=args.candidate, reserved_start=FINAL_HOLDOUT_START, data_end=end, scratch=scratch, salt=salt_path.read_bytes())
        report = write_report(result, ROOT / "reports" / "final_evaluation", ROOT / "outputs" / "final_evaluation", header)
    shutil.rmtree(scratch, ignore_errors=True)

    print(json.dumps({k: report[k] for k in ("mode", "reserved_start", "data_end", "cohorts", "requests_by_status", "summary")}, indent=1, default=str))
    print(result["by_horizon"][result["by_horizon"]["group"] == "answered requests"].round(4).to_string(index=False))
    print(json.dumps({"criteria": report["criteria"], "candidate_against_reference": report["candidate_against_reference"], "decision": report["decision"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
