"""The prospective evaluation, or a rehearsal of it, one step at a time.

    python -m benchmarks.request_signals.prospective.run all --mode rehearsal --store S --legacy L --layer F --work W --out O

Steps, each a process of its own
--------------------------------
tables     the final copy and the earliest copy of the City's file, each with the legacy files, as the product's case table
prepare    the inputs of every request, who could have used which file, the place labels, the counting curves, what the daily copies say
frames     the rows a set of trees is fitted on (released, refit, operational)
fit        one set of trees from its rows, and nothing else in memory
forecast   every recipe's closing curve for every request of the window
begin      the run-once log: this run is on record as started
score      the protocol's tables and report, and the run on record as completed, or as failed

Why they are apart
------------------
Fitting the released trees takes about 6 GB for a few minutes, on a machine that may have 8. Each fit is
therefore a process that holds its rows and nothing else, and gives its memory back when it ends.

Everything before ``begin`` reads no outcome of a request of the window for scoring. It can fail and be run
again as often as needed. ``begin`` and ``score`` are quick. A crash in the heavy part can therefore never use
up the single run of the protocol.

Two modes
---------
protocol   the window of 28 December 2026 to 21 February 2027, on a copy published on 2 March 2027 or later.
           Refused before that day.
rehearsal  six weeks of development (28 September to 8 November 2026). Every table is cut at the start of the
           reserved period before anything is done with it, so that no reserved case is ever in memory.

Which trees
-----------
released     the released recipe fitted as of 23 November 2026 from the earliest copy in the store and the
             legacy files. The release's own trees were fitted from the files of 22 December. The earliest copy
             the study kept is of the next day, which is as near to that as a machine without those files can get.
refit        the same recipe, fitted as of the first moment of the window from the final copy
operational  the refit rows with ten more inputs
The first two go through ``b311.training`` and ``b311.pooled`` exactly as ``fit_recipe`` does.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from b311.asof import as_of
from b311.config import FINAL_HOLDOUT_START
from b311.experiments import Prepared
from b311.features import information_cutoff
from b311.pooled import LEGACY_FLAG, legacy_training_rows, prepare_legacy
from b311.target import horizon_labels
from b311.training import new_system_training_data
from benchmarks.next_model.tracking import cutoffs_ns
from benchmarks.request_signals import pace
from benchmarks.request_signals.daily_collection import collect
from benchmarks.request_signals.prospective import data, evaluate, frozen, recipes

MODULE = "benchmarks.request_signals.prospective.run"
TREES = ("released", "refit", "operational")


@dataclass(frozen=True)
class Plan:
    mode: str
    window: evaluate.Window
    released_as_of: pd.Timestamp
    refit_as_of: pd.Timestamp
    final_not_before: Optional[date]


PLANS = {
    "protocol": Plan("protocol", evaluate.PROTOCOL, FINAL_HOLDOUT_START, evaluate.PROTOCOL.first, date(2027, 3, 2)),
    "rehearsal": Plan("rehearsal", evaluate.Window(pd.Timestamp("2026-09-28 00:00:00"), pd.Timestamp("2026-11-08 23:59:59"), FINAL_HOLDOUT_START, "a rehearsal on six weeks of development"),
                      pd.Timestamp("2026-08-24 00:00:00"), pd.Timestamp("2026-09-28 00:00:00"), None),
}


class Refused(RuntimeError):
    """The step may not run. The message is a whole sentence and holds nothing read from a case."""


def say(message: str) -> None:
    print(message, flush=True)                                                # safe: step names, file counts, timings


def peak_memory_mb() -> float:
    """The most memory this process has held, in megabytes."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024.0 if sys.platform != "darwin" else 1024.0 * 1024.0)
    except ImportError:                                                       # Windows
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return float("nan")
        return counters.PeakWorkingSetSize / (1024.0 * 1024.0)


class Work:
    """The folder the steps hand their results to one another in. It never leaves the machine the evaluation runs on."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write_json(self, name: str, content: Dict[str, Any]) -> None:
        self.path(name).write_text(json.dumps(content, indent=1, default=str) + "\n", encoding="utf-8")

    def read_json(self, name: str) -> Dict[str, Any]:
        return json.loads(self.path(name).read_text(encoding="utf-8"))

    def cost(self, step: str, started: float) -> None:
        self.write_json(f"cost/{step}.json", {"step": step, "seconds": round(time.time() - started, 1), "peak_memory_mb": round(peak_memory_mb(), 0)})

    def save_prepared(self, prep: Prepared) -> None:
        prep.cases.to_parquet(self.path("prepared/cases.parquet"), index=False)
        prep.features.to_parquet(self.path("prepared/features.parquet"), index=False)
        prep.outcomes.to_parquet(self.path("prepared/outcomes.parquet"), index=False)
        self.write_json("prepared/end.json", {"end": str(pd.Timestamp(prep.development_end))})

    def load_prepared(self) -> Prepared:
        outcomes = pd.read_parquet(self.path("prepared/outcomes.parquet"))
        return Prepared(pd.read_parquet(self.path("prepared/cases.parquet")), pd.read_parquet(self.path("prepared/features.parquet")), outcomes, horizon_labels(outcomes),
                        pd.Timestamp(self.read_json("prepared/end.json")["end"]))


def plan_of(args) -> Plan:
    return PLANS[args.mode]


def recipes_unchanged() -> None:
    wrong = frozen.verify()
    if wrong:
        raise Refused("A recipe file is not the one of the protocol commit: " + "; ".join(wrong[:5]) + ". Nothing was computed.")


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------

def step_tables(args) -> None:
    started, plan, work = time.time(), plan_of(args), Work(args.work)
    recipes_unchanged()
    copies = data.open_store(args.store)
    if plan.mode == "protocol":
        today = collect.boston(collect.utc_now()).date()
        if today < plan.final_not_before:
            raise Refused(f"The evaluation of the protocol may not run before {plan.final_not_before:%d %B %Y}. Today is {today:%d %B %Y} in Boston.")
        final = data.final_copy(copies, plan.final_not_before)
        end = data.table_end(final)
    else:
        final, end = copies.manifest[-1], FINAL_HOLDOUT_START
    earliest = copies.manifest[0]
    scratch = work.path("scratch/x").parent
    legacy = data.legacy_cases(args.legacy, log=say)
    new_final, _ = data.new_system_cases(copies, final, scratch)
    new_release = new_final if earliest is final else data.new_system_cases(copies, earliest, scratch)[0]
    if plan.mode == "rehearsal":                                              # development only: nothing opened or closed in the reserved period stays in memory
        legacy, new_final, new_release = (as_of(frame, FINAL_HOLDOUT_START) for frame in (legacy, new_final, new_release))
    final_table = data.combine(new_final, legacy)
    final_table.to_parquet(work.path("tables/final.parquet"), index=False)
    release_table = final_table if new_release is new_final else data.combine(new_release, legacy)
    release_table.to_parquet(work.path("tables/release.parquet"), index=False)
    legacy_facts_file = Path(args.legacy) / "legacy_manifest.json"
    work.write_json("facts.json", {
        "mode": plan.mode, "window": {"first": str(plan.window.first), "last": str(plan.window.last)}, "table_ends": str(end),
        "final_copy": {"file": final["copy"]["file"], "sha256": final["copy"]["sha256"], "published_boston_date": final["published_boston_date"], "schema": data.schema_status(final)},
        "earliest_copy": {"file": earliest["copy"]["file"], "sha256": earliest["copy"]["sha256"], "published_boston_date": earliest["published_boston_date"]},
        "copies_in_the_store": len(copies.manifest), "copies_set_aside_for_validation_problems": len(copies.set_aside),
        "legacy_files": json.loads(legacy_facts_file.read_text(encoding="utf-8")).get("files") if legacy_facts_file.exists() else "no record of the fetch",
        "final_table_fingerprint": data.table_fingerprint(final_table), "release_table_fingerprint": data.table_fingerprint(release_table),
        "protocol_commit": frozen.PROTOCOL_COMMIT, "recipe_files_checked": len(frozen.listed())})
    say(f"tables: final copy published {final['published_boston_date']}, earliest {earliest['published_boston_date']}, {len(copies.manifest)} copies in the store, table ends {end}")
    work.cost("tables", started)


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

def step_prepare(args) -> None:
    started, plan, work = time.time(), plan_of(args), Work(args.work)
    facts = work.read_json("facts.json")
    copies = data.open_store(args.store)
    final = next(entry for entry in copies.manifest if entry["copy"]["file"] == facts["final_copy"]["file"])
    end = pd.Timestamp(facts["table_ends"])
    new_system = pd.read_parquet(work.path("tables/final.parquet"), filters=[("source_system", "==", data.NEW_SYSTEM)])      # the legacy rows are not needed here
    prep, state = data.prepare_open(new_system, end)
    del new_system
    evaluate.guard(plan.window, prep)
    opened_all = pd.to_datetime(prep.cases["opened_at"])
    rows = np.flatnonzero(((opened_all >= plan.window.first) & (opened_all <= plan.window.last)).to_numpy())
    opened = opened_all.iloc[rows].reset_index(drop=True)

    layer = data.frozen_layer(args.layer)
    where = data.place_codes(copies, final, prep.cases["case_id"], layer)
    later = None
    if getattr(args, "later_layer", None) and Path(args.later_layer).exists():
        later_features, later_facts = data.read_layer(args.later_layer)
        later = {"sha256": later_facts["sha256"], "same_bytes": later_facts["sha256"] == data.OPEN_SPACE_SHA256,
                 "requests_whose_place_differs_under_the_later_layer": int((data.place_codes(copies, final, prep.cases["case_id"], later_features)[rows] != where[rows]).sum())}

    first_day, last_day = plan.window.first.date(), plan.window.last.date()
    days = data.calendar(copies, first_day - timedelta(days=1), last_day)
    filed = opened.dt.strftime("%Y-%m-%d").value_counts()
    days["requests_filed"] = days["day"].map(filed).fillna(0).astype(int)
    used = data.cutoff_used(opened, days)
    features, not_answered = data.inputs_at(prep, state, rows, used)
    on_older_file = (used != information_cutoff(opened)).to_numpy()

    has_point, inside = where != 2, where == 1
    extra = recipes.extra_inputs(prep, has_point, inside)
    extra_rows = extra.iloc[rows].reset_index(drop=True).copy()
    if on_older_file.any():                                                   # the pace numbers of the file each of these requests really had
        unique = pd.DatetimeIndex(sorted(used.unique()))
        known = used.map(pd.Series(cutoffs_ns(unique), index=unique)).to_numpy(dtype="int64")
        older = pace.pace_features(prep, rows[on_older_file], known[on_older_file])
        for name in recipes.PACE_INPUTS:
            extra_rows.loc[on_older_file, name] = older[name[len("city_"):]].to_numpy()

    counting = recipes.counting_curves(prep, rows, where, log=say, counted_at=data.counted_at(opened, used))
    window_days = int((last_day - first_day).days + 1)
    validity: Dict[str, Any] = {"same_day_copies": data.same_day_copies(copies, first_day, last_day), "days_in_the_window": window_days, "copies_in_the_store": len(copies.manifest),
                                **data.channel_changes(copies, first_day, last_day, evaluate.MAX_CHANNEL_CHANGE),
                                "days_the_city_did_not_publish": int((days["city_published"] == "no").sum()),
                                "days_without_a_check": int(days["city_published"].astype(str).str.startswith("not known").sum()),
                                "days_with_added_columns": int((days["schema"] == "additional columns ignored").sum()),
                                "requests_on_an_older_file_than_scheduled": int(on_older_file.sum()), "requests_filed_after_96_hours_without_a_file": int(not_answered.sum()),
                                "final_copy_published": facts["final_copy"]["published_boston_date"], "final_copy_columns": facts["final_copy"]["schema"],
                                "released_trees_fitted_from_the_copy_of": facts["earliest_copy"]["published_boston_date"], "open_space_layer": "the copy of 23 December 2026, byte for byte"}
    if later is not None:
        validity.update({"later_open_space_layer_is_the_same_file": later["same_bytes"],
                         "requests_whose_place_differs_under_the_later_layer": later["requests_whose_place_differs_under_the_later_layer"]})
    changed = data.first_copy_against_final(copies, final, plan.window.first, plan.window.last)

    work.save_prepared(prep)
    np.save(work.path("prepared/rows.npy"), rows); np.save(work.path("prepared/where.npy"), where); np.save(work.path("prepared/not_answered.npy"), not_answered)
    features.to_parquet(work.path("prepared/window_features.parquet"), index=False)
    extra.assign(case_id=prep.cases["case_id"].astype(str).to_numpy()).to_parquet(work.path("prepared/extra.parquet"), index=False)
    extra_rows.to_parquet(work.path("prepared/window_extra.parquet"), index=False)
    np.savez_compressed(work.path("prepared/counting.npz"), **counting)
    work.write_json("prepared/validity.json", validity)
    days.to_parquet(work.path("prepared/days.parquet"), index=False); changed.to_parquet(work.path("prepared/changed.parquet"), index=False)   # private, like the rest of the work folder
    say(f"prepare: {len(rows):,} requests in the window; same-day copies {validity['same_day_copies']} of {window_days}")
    work.cost("prepare", started)


# ---------------------------------------------------------------------------
# frames, fit
# ---------------------------------------------------------------------------

def step_frames(args) -> None:
    started, plan, work = time.time(), plan_of(args), Work(args.work)
    which = args.which
    table = pd.read_parquet(work.path("tables/release.parquet" if which == "released" else "tables/final.parquet"))
    cutoff = plan.released_as_of if which == "released" else plan.refit_as_of
    new = new_system_training_data(table, cutoff)                             # the three calls of b311.training.fit_recipe, in its order
    history = prepare_legacy(table, new.view, cutoff)
    legacy_x, legacy_y = legacy_training_rows(history, cutoff)
    del table
    columns, new_x = list(new.features.columns), new.features
    if which == "operational":
        extra = pd.read_parquet(work.path("prepared/extra.parquet")).drop_duplicates("case_id").set_index("case_id")[recipes.OPERATIONAL_INPUTS]
        ids = new.view["case_id"].astype(str)
        if not ids.isin(extra.index).all():
            raise Refused("The operational inputs could not be lined up with the training rows.")
        mine = extra.reindex(ids.to_numpy())
        new_x = pd.concat([new_x.reset_index(drop=True), mine.reset_index(drop=True)], axis=1)
        legacy_x = legacy_x.assign(**{name: np.nan for name in recipes.OPERATIONAL_INPUTS})
        columns = columns + recipes.OPERATIONAL_INPUTS
    both_x = pd.concat([new_x[columns].assign(**{LEGACY_FLAG: 0.0}), legacy_x[columns + [LEGACY_FLAG]]], ignore_index=True)
    both_y = pd.concat([new.outcomes, legacy_y], ignore_index=True)
    both_x.to_parquet(work.path(f"frames/{which}_x.parquet"), index=False); both_y.to_parquet(work.path(f"frames/{which}_y.parquet"), index=False)
    work.write_json(f"frames/{which}.json", {"trees": which, "fitted_as_of": str(cutoff), "new_system_rows": int(len(new_x)), "legacy_rows": int(len(legacy_x)), "inputs": len(columns) + 1,
                                             "legacy_left_out": history.excluded})
    say(f"frames {which}: as of {cutoff:%d %B %Y}, {len(new_x):,} new-system and {len(legacy_x):,} legacy rows, {len(columns) + 1} inputs")
    work.cost(f"frames_{which}", started)


def step_fit(args) -> None:
    started, work = time.time(), Work(args.work)
    which = args.which
    model = recipes.fit_frames(pd.read_parquet(work.path(f"frames/{which}_x.parquet")), pd.read_parquet(work.path(f"frames/{which}_y.parquet")), rounds=args.rounds, threads=args.threads)
    stored = recipes.trees_to_text(model)
    work.path(f"models/{which}.txt").write_text(stored["text"], encoding="utf-8", newline="\n")
    import hashlib
    import lightgbm
    work.write_json(f"models/{which}.json", {**stored["meta"], "rounds": args.rounds, "seed": recipes.SEED, "lightgbm": lightgbm.__version__, "python": sys.version.split()[0],
                                             "text_sha256": hashlib.sha256(stored["text"].encode("utf-8")).hexdigest()})
    say(f"fit {which}: {args.rounds} rounds in {time.time() - started:.0f} s, peak memory {peak_memory_mb():,.0f} MB")
    work.cost(f"fit_{which}", started)


# ---------------------------------------------------------------------------
# forecast
# ---------------------------------------------------------------------------

def step_forecast(args) -> None:
    started, work = time.time(), Work(args.work)
    features = pd.read_parquet(work.path("prepared/window_features.parquet"))
    extra_rows = pd.read_parquet(work.path("prepared/window_extra.parquet"))
    counting = dict(np.load(work.path("prepared/counting.npz")))
    curves = {}
    for which in TREES:
        model = recipes.trees_from_text(work.path(f"models/{which}.txt").read_text(encoding="utf-8"), work.read_json(f"models/{which}.json"))
        inputs = pd.concat([features, extra_rows], axis=1) if which == "operational" else features
        curves[which] = model.predict_cif(inputs[[c for c in model.feature_columns if c != LEGACY_FLAG]].assign(**{LEGACY_FLAG: 0.0}))
    forecasts = recipes.assemble(counting, curves["released"], curves["refit"], curves["operational"])
    np.savez_compressed(work.path("forecast/curves.npz"), **{f"long__{name}": curve for name, curve in forecasts.long.items()}, **{f"short__{name}": curve for name, curve in forecasts.short.items()})
    say(f"forecast: {len(features):,} requests, {len(forecasts.long)} recipes")
    work.cost("forecast", started)


def load_forecasts(work: Work) -> recipes.Forecasts:
    forecasts = recipes.Forecasts()
    for key, curve in np.load(work.path("forecast/curves.npz")).items():
        kind, name = key.split("__", 1)
        (forecasts.long if kind == "long" else forecasts.short)[name] = curve
    for file in sorted((work.root / "cost").glob("*.json")):
        cost = json.loads(file.read_text(encoding="utf-8"))
        forecasts.seconds[f"{cost['step']}: time"] = cost["seconds"]
        forecasts.seconds[f"{cost['step']}: most memory held"] = cost["peak_memory_mb"]
    return forecasts


# ---------------------------------------------------------------------------
# begin, score
# ---------------------------------------------------------------------------

def step_begin(args) -> None:
    plan, work = plan_of(args), Work(args.work)
    recipes_unchanged()
    if not work.path("forecast/curves.npz").exists():
        raise Refused("There are no forecasts to score yet. Run the steps before this one.")
    facts = work.read_json("facts.json")
    if facts["mode"] != plan.mode:
        raise Refused("The forecasts in the work folder were made for the other mode.")
    header = {"kind": "the one run of the protocol" if plan.mode == "protocol" else "a rehearsal on development requests", "window": facts["window"], "table_ends": facts["table_ends"],
              "final_copy": facts["final_copy"], "earliest_copy": facts["earliest_copy"], "final_table_fingerprint": facts["final_table_fingerprint"],
              "protocol_commit": facts["protocol_commit"], "trees": {which: work.read_json(f"models/{which}.json")["text_sha256"] for which in TREES}}
    run_number = evaluate.Log(args.out).start(header, getattr(args, "rerun_reason", None) or None)
    say(f"begin: run {run_number} is on record as started")


def step_score(args) -> None:
    plan, work, out = plan_of(args), Work(args.work), Path(args.out)
    log = evaluate.Log(out)
    state = log.state()
    if state["state"] != "started":
        raise Refused(f"No run is in progress (the log shows run {state['run_number']}, {state['state']}). A run begins with the step before this one.")
    run_number = state["run_number"]
    try:
        prep = work.load_prepared()
        forecasts = load_forecasts(work)
        extras = {"days": pd.read_parquet(work.path("prepared/days.parquet")), "copies_against_the_final_file": pd.read_parquet(work.path("prepared/changed.parquet"))}
        summary = evaluate.run(prep, plan.window, forecasts, np.load(work.path("prepared/where.npy")), np.load(work.path("prepared/rows.npy")), out,
                               validity=work.read_json("prepared/validity.json"), not_answered=np.load(work.path("prepared/not_answered.npy")), extras=extras)
        files = sorted(p.name for p in out.iterdir() if p.is_file() and p.name != log.path.name)
        for name in files:                                                    # read every result back before calling the run finished
            path = out / name
            pd.read_csv(path) if path.suffix == ".csv" else (json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else path.read_text(encoding="utf-8"))
        log.complete(run_number, files, decision={"thresholds": summary["thresholds"], "tests_passed": summary["tests_passed"], "promotion": summary["promotion"]},
                     checks=["every recipe file is the one of the protocol commit", "every table was written through the classification of report_fields.py",
                             "every result file was read back from disk"])
        log.verified()
    except BaseException as error:
        try:
            log.fail(run_number, error)
        except Exception:
            pass
        raise
    say(f"score: run {run_number} is on record as completed, with {len(files)} result files")


# ---------------------------------------------------------------------------
# all: the steps in order, each in a process of its own
# ---------------------------------------------------------------------------

def step_all(args) -> None:
    common = ["--mode", args.mode, "--work", str(args.work)]
    place = ["--store", str(args.store), "--layer", str(args.layer)] + (["--later-layer", str(args.later_layer)] if args.later_layer else [])
    fits = ["--rounds", str(args.rounds)] + (["--threads", str(args.threads)] if args.threads else [])
    steps: List[List[str]] = [["tables", *common, "--store", str(args.store), "--legacy", str(args.legacy)], ["prepare", *common, *place]]
    for which in TREES:
        steps += [["frames", *common, "--which", which], ["fit", *common, "--which", which, *fits]]
    steps += [["forecast", *common], ["begin", *common, "--out", str(args.out)] + (["--rerun-reason", args.rerun_reason] if args.rerun_reason else []), ["score", *common, "--out", str(args.out)]]
    for step in steps:
        done = subprocess.run([sys.executable, "-m", MODULE, *step], cwd=ROOT)
        if done.returncode:
            raise Refused(f"The step '{step[0]}' stopped with an error. The steps after it were not run.")


STEPS = {"tables": step_tables, "prepare": step_prepare, "frames": step_frames, "fit": step_fit, "forecast": step_forecast, "begin": step_begin, "score": step_score, "all": step_all}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=sorted(STEPS))
    parser.add_argument("--mode", choices=sorted(PLANS), required=True)
    parser.add_argument("--work", type=Path, required=True, help="a private folder the steps hand their results on in")
    parser.add_argument("--store", type=Path, help="the folder of daily copies")
    parser.add_argument("--legacy", type=Path, help="the folder of the City's legacy yearly files")
    parser.add_argument("--layer", type=Path, help="the Open Space layer of 23 December 2026")
    parser.add_argument("--later-layer", type=Path, default=None, help="the Open Space layer as published now, to count how many labels would differ")
    parser.add_argument("--out", type=Path, help="where the run-once log and the results go")
    parser.add_argument("--which", choices=TREES)
    parser.add_argument("--rounds", type=int, default=recipes.ROUNDS, help="400 is the release setting. Anything else is for a quick check of the code only")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--rerun-reason", default=None, help="needed for any run after the first, and written beside it")
    args = parser.parse_args(argv)
    if args.mode == "protocol" and args.rounds != recipes.ROUNDS:
        say("Refused: the protocol's run uses the release setting of 400 rounds.")
        return 2
    needed = {"tables": ("store", "legacy"), "prepare": ("store", "layer"), "frames": ("which",), "fit": ("which",), "begin": ("out",), "score": ("out",),
              "all": ("store", "legacy", "layer", "out")}.get(args.step, ())
    missing = [name for name in needed if getattr(args, name) is None]
    if missing:
        parser.error(f"the step '{args.step}' needs " + ", ".join("--" + name for name in missing))
    try:
        STEPS[args.step](args)
    except (Refused, data.StoreProblem, evaluate.NotScorable) as reason:
        say(f"Refused: {reason}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
