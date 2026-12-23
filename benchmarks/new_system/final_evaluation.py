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
   yet, under keyed hashes only, and records the file's hash.
6. Reads the report and the stored forecasts back from disk and checks
   them against what was computed, and only then records the run as
   finished.

Start, failure and completion
-----------------------------
The run writes ``started`` to the unlock log before it reads a reserved
outcome, ``failed`` if it stops with an error, and ``completed`` only
after step 6, with a hash of every result file. The lock on the reserved
period (``b311/holdout.py``) opens on a verified ``completed`` record and
on nothing less, so a run that started and died does not let production
train on reserved data.

Running it
----------
  --rehearse    run the whole procedure on development data only, with a
                pretend reserved period. Reads no reserved outcome.
  --unlock      the real thing. Refuses to run a second time without
                --rerun-reason (recorded), whatever became of the first
                run, and refuses uncommitted code.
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
from b311 import holdout
from b311.dataset import build_cases
from b311.evaluate import ece, interval_scores
from b311.ops.pipeline import Snapshot, replay_forecasts
from b311.ops.registry import load_or_create_salt, match_keys
from b311.recipes import RECIPES
from b311.release import data_cutoff
from b311.schema import NEW_SYSTEM
from b311.snapshot import SnapshotStore
from b311.stats import paired_block_bootstrap
from b311.target import horizon_labels, outcome_frame
from b311.training import fit_recipe

REFERENCE, NO_SKILL = "service_curve_daily", "overall_curve"
STORED_NAME = "stored_forecasts.parquet"
COHORT_GROUP = "answered requests, 7-day cohort"
# Nothing that could point back to a case may be saved with the forecasts: the keyed hash is the only link.
IDENTIFYING_COLUMNS = {"case_id", "case_key", "service", "service_raw", "neighborhood", "opened_at", "closed_at", "address", "latitude", "longitude", "zip_code"}
LIMITS = {"R1_gain_over_no_skill": 0.20, "R2_tolerance_vs_reference": 0.02, "R3_average_gap": 0.05, "R3_calibration_gap": 0.06, "R4_range": 0.06,
          "R5_service_gap": 0.10, "R5_service_min_requests": 200, "R5_share_in_failing_services": 0.25, "R6_supported_share": 0.85, "fourteen_day_gap": 0.05}


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes_to_tracked_files": bool(run("status", "--porcelain", "--untracked-files=no"))}


def per_case_loss(table: pd.DataFrame, labels: pd.DataFrame, horizons) -> np.ndarray:
    return np.mean([(table[f"closed_within_{int(h)}d"].to_numpy(dtype="float64") - labels[f"closed_within_{int(h)}d"].to_numpy(dtype="float64")) ** 2 for h in horizons], axis=0)


def decide(criteria: dict, candidate: str) -> dict:
    """What is released, from the pass and fail of each criterion (plan, section 5, "What follows from each outcome").

    A model can be released when it passes R1, R3, R4 and R6 and its
    failing services (R5) hold no more than a quarter of answered
    requests. The candidate must also pass R2. If the candidate cannot be
    released and the reference can, the reference is. Otherwise no
    forecast is released. Services that fail R5 under the released model
    are shown as "limited", and the 14- and 30-day figures are shown only
    if the 14-day check passed.
    """
    def releasable(name: str, need_r2: bool) -> bool:
        r = criteria[name]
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
        decision["services_released_as_limited"] = list(criteria[released]["R5"]["value"]["services_over_limit"])
        fourteen = criteria[released].get("fourteen_day_check")
        decision["show_14_and_30_day_figures"] = bool(fourteen["passed"]) if fourteen else False
    return decision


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
            # Two ways of grouping answered requests, and they are not the same thing. "Own cohort" is every answered
            # request old enough for this horizon: the fullest picture of the horizon. "7-day cohort" is the plan's
            # definition of "answered requests" for the release criteria: the same requests at 1, 3 and 7 days.
            groups = [("all requests", ~np.isnan(y)), ("answered requests", ~np.isnan(y) & answered)]
            if h in HEADLINE_HORIZONS:
                groups.append((COHORT_GROUP, seven & answered))
            for group, mask in groups:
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
        c = by_horizon[(by_horizon["model"] == name) & (by_horizon["group"] == COHORT_GROUP)].set_index("horizon_days")
        big = services[(services["model"] == name) & (services["answered_requests"] >= LIMITS["R5_service_min_requests"])]
        failing = big[big["gap"].abs() > LIMITS["R5_service_gap"]]
        gain = 1.0 - s["primary_answered"] / summary[NO_SKILL]["primary_answered"]
        # R3 is judged on "answered requests", which the plan defines as supported requests in the 7-day cohort.
        worst_gap = float(c.loc[list(HEADLINE_HORIZONS), "gap"].abs().max()); worst_cal = float(c.loc[list(HEADLINE_HORIZONS), "calibration_gap"].max())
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

    decision = decide(results, candidate)

    # What is saved: one row per reserved request under its keyed hash, what the product would have done with it,
    # and every model's chance of closure at every horizon. No case number, service, place or time.
    stored = requests[["match_key"]].copy()
    stored["status"] = status
    for name in models:
        for h in HORIZON_DAYS:
            stored[f"{name}__closed_within_{int(h)}d"] = models[name]["table"][f"closed_within_{int(h)}d"].to_numpy(dtype="float64")
    return {"candidate": candidate, "summary": summary, "cohorts": cohorts, "by_horizon": by_horizon, "by_service": services, "criteria": results, "comparison": comparison,
            "decision": decision, "stored_forecasts": stored, "status_counts": {str(k): int(v) for k, v in pd.Series(status).value_counts().items()},
            "training": {name: models[name]["training"] for name in names}, "seconds": round(time.time() - started, 1),
            # kept in memory only, for the read-back check of what was saved
            "labels": labels, "seven_day_cohort": seven, "answered": answered}


def write_report(result: dict, folder: Path, forecasts_path: Path, header: dict) -> dict:
    """Write the report tables and the stored forecasts. Text files get Unix line endings on every machine."""
    folder.mkdir(parents=True, exist_ok=True); forecasts_path.parent.mkdir(parents=True, exist_ok=True)
    result["stored_forecasts"].to_parquet(forecasts_path, index=False)
    digest = hashlib.sha256(forecasts_path.read_bytes()).hexdigest()
    result["by_horizon"].round(5).to_csv(folder / "by_horizon.csv", index=False, lineterminator="\n")
    result["by_service"].round(5).to_csv(folder / "by_service.csv", index=False, lineterminator="\n")
    report = {**header, "cohorts": result["cohorts"], "requests_by_status": result["status_counts"], "summary": result["summary"], "criteria": result["criteria"],
              "candidate_against_reference": result["comparison"], "decision": result["decision"], "limits": LIMITS, "training": result["training"],
              "stored_forecasts": {"file": forecasts_path.name, "sha256": digest, "rows": int(len(result["stored_forecasts"])),
                                   "columns": list(result["stored_forecasts"].columns),
                                   "note": "one row per reserved request under a keyed hash. No case number, service, place or time is stored"},
              "seconds": result["seconds"]}
    with open(folder / "summary.json", "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, indent=1, default=str) + "\n")
    return report


class SavedResultsDoNotMatch(RuntimeError):
    """What was read back from disk is not what the evaluation computed."""


def verify_saved(result: dict, folder: Path, forecasts_path: Path) -> list:
    """Read the saved forecasts and the report back from disk and check them against what was computed.

    Returns the list of checks that passed. Raises ``SavedResultsDoNotMatch``
    on the first one that does not. The run is recorded as finished only
    after this returns, so "finished" always means "saved and verified".
    """
    checks = []
    expected = result["stored_forecasts"]
    saved = pd.read_parquet(forecasts_path)
    if list(saved.columns) != list(expected.columns) or len(saved) != len(expected):
        raise SavedResultsDoNotMatch(f"the saved forecasts have {len(saved)} rows and columns {list(saved.columns)[:4]}..., not what was computed")
    leaked = IDENTIFYING_COLUMNS & set(saved.columns)
    if leaked:
        raise SavedResultsDoNotMatch(f"the saved forecasts carry identifying columns: {sorted(leaked)}")
    if saved["match_key"].isna().any() or not saved["match_key"].is_unique or not (saved["match_key"].astype(str).str.len() == 32).all():
        raise SavedResultsDoNotMatch("the saved forecasts do not hold exactly one keyed hash per request")
    if not (saved["match_key"].to_numpy() == expected["match_key"].to_numpy()).all() or not (saved["status"].to_numpy() == expected["status"].to_numpy()).all():
        raise SavedResultsDoNotMatch("the saved requests are not the requests that were scored")
    checks.append(f"the saved forecasts hold one row for each of the {len(saved):,} reserved requests, under keyed hashes only")

    labels, cohort, answered = result["labels"], result["seven_day_cohort"], result["answered"]
    for name, numbers in result["summary"].items():
        table = saved[[f"{name}__closed_within_{int(h)}d" for h in HORIZON_DAYS]].to_numpy(dtype="float64")
        if not np.isfinite(table).all() or (table < -1e-9).any() or (table > 1 + 1e-9).any() or (np.diff(table, axis=1) < -1e-9).any():
            raise SavedResultsDoNotMatch(f"the saved forecasts of {name} are not valid chances that never decrease with the horizon")
        loss = np.mean([(saved[f"{name}__closed_within_{int(h)}d"].to_numpy(dtype="float64") - labels[f"closed_within_{int(h)}d"].to_numpy(dtype="float64")) ** 2
                        for h in HEADLINE_HORIZONS], axis=0)
        for mask, key in ((cohort, "primary_all_requests"), (cohort & answered, "primary_answered")):
            if not abs(float(loss[mask].mean()) - numbers[key]) <= 1e-12:
                raise SavedResultsDoNotMatch(f"scoring the saved forecasts of {name} gives {float(loss[mask].mean())!r}, the report says {numbers[key]!r} ({key})")
    checks.append("scoring the saved forecasts again gives the reported primary score of every model, on all requests and on answered requests")

    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(forecasts_path.read_bytes()).hexdigest()
    if report.get("stored_forecasts", {}).get("sha256") != digest or report["stored_forecasts"].get("rows") != len(saved):
        raise SavedResultsDoNotMatch("the report does not name the saved forecasts by their hash and row count")
    if "release" not in report.get("decision", {}) or result["candidate"] not in report.get("criteria", {}) or report.get("summary") != json.loads(json.dumps(result["summary"])):
        raise SavedResultsDoNotMatch("the report on disk does not state the decision, the criteria and the scores that were computed")
    checks.append("the report on disk states the decision, the criteria and the scores that were computed, and names the saved forecasts by their hash")

    for name, frame in (("by_horizon.csv", result["by_horizon"]), ("by_service.csv", result["by_service"])):
        table = pd.read_csv(folder / name)
        if len(table) != len(frame) or list(table.columns) != list(frame.columns):
            raise SavedResultsDoNotMatch(f"{name} on disk is not the table that was computed")
    checks.append("the tables by horizon and by service can be read back and have the rows that were computed")
    return checks


def run_evaluation(cases: pd.DataFrame, header: dict, *, candidate: str, reserved_start: pd.Timestamp, data_end: pd.Timestamp, salt: bytes,
                   report_dir: Path, forecasts_path: Path, log_path: Path, root: Path, scratch: Path, rerun_reason=None, log=print) -> tuple:
    """One evaluation from start to verified finish, with every step on the record.

    ``started`` is written before a reserved outcome is read. Whatever goes
    wrong after that is written as ``failed`` and raised. ``completed`` is
    written last, after the saved results have been read back and checked.
    """
    run = holdout.record_started({**header, "reserved_start": str(reserved_start), "data_end": str(data_end)}, rerun_reason=rerun_reason, log_path=log_path)
    try:
        result = evaluate(cases, candidate=candidate, reserved_start=reserved_start, data_end=data_end, scratch=scratch, salt=salt, log=log)
        report = write_report(result, report_dir, forecasts_path, {**header, "run_number": run, "reserved_start": str(reserved_start), "data_end": str(data_end)})
        checks = verify_saved(result, report_dir, forecasts_path)
        files = [path.resolve().relative_to(Path(root).resolve()).as_posix()
                 for path in (report_dir / "summary.json", report_dir / "by_horizon.csv", report_dir / "by_service.csv", forecasts_path)]
        holdout.record_completed(run, files, decision=report["decision"], checks=checks, log_path=log_path, root=root)
    except BaseException as error:  # noqa: BLE001 - an interrupted run is a failed run too, and must be on the record
        holdout.record_failed(run, error, log_path=log_path)
        raise
    log(f"run {run} finished and verified: {len(checks)} checks on the saved results passed")
    return result, report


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
        header.update(mode="rehearsal on development data")
        outside_git = ROOT / "outputs" / "final_evaluation_rehearsal"
        rehearsal_log = outside_git / "unlock_log.jsonl"
        rehearsal_log.unlink(missing_ok=True)                    # a rehearsal keeps no history; the real log is never touched here
        result, report = run_evaluation(cases, header, candidate=args.candidate, reserved_start=pd.Timestamp(args.rehearsal_start), data_end=FINAL_HOLDOUT_START,
                                        salt=b"rehearsal", report_dir=ROOT / "reports" / "final_evaluation_rehearsal", forecasts_path=outside_git / STORED_NAME,
                                        log_path=rehearsal_log, root=ROOT, scratch=scratch)
    else:
        state = holdout.evaluation_state()
        if state["run_number"] > 0 and not args.rerun_reason:
            raise SystemExit(f"Run {state['run_number']} of the final evaluation is already on record ({state['state']}). The reserved outcomes may have been read. "
                             "Another run needs --rerun-reason, which is recorded.")
        if code["uncommitted_changes_to_tracked_files"]:
            raise SystemExit("Tracked files have uncommitted changes. Commit first, so the evaluation can be tied to a code version.")
        salt = load_or_create_salt(ROOT / "data" / "ops" / "match_salt")     # the key the monitoring jobs use too, so stored forecasts can meet later outcomes
        end = data_cutoff(cases)
        header.update(mode="final evaluation")
        report_dir = holdout.UNLOCK_LOG.parent
        result, report = run_evaluation(cases, header, candidate=args.candidate, reserved_start=FINAL_HOLDOUT_START, data_end=end, salt=salt,
                                        report_dir=report_dir, forecasts_path=report_dir / STORED_NAME, log_path=holdout.UNLOCK_LOG, root=ROOT, scratch=scratch,
                                        rerun_reason=args.rerun_reason)
    shutil.rmtree(scratch, ignore_errors=True)

    print(json.dumps({k: report[k] for k in ("mode", "reserved_start", "data_end", "cohorts", "requests_by_status", "summary")}, indent=1, default=str))
    print(result["by_horizon"][result["by_horizon"]["group"] != "all requests"].round(4).to_string(index=False))
    print(json.dumps({"criteria": report["criteria"], "candidate_against_reference": report["candidate_against_reference"], "decision": report["decision"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
