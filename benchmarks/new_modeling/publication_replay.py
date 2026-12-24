"""M3. Eight sequential publication-aware refits; keep all individual estimates in memory."""
from __future__ import annotations

import argparse
import gc
import hashlib
import platform
import time
from datetime import datetime, timezone

import lightgbm
import numpy as np
import pandas as pd

from benchmarks.new_modeling import clock_blend as cb, clock_blend_study as m2, common, fields
from benchmarks.new_modeling import maturity as stats, maturity_data as source, publication_fit as training
from benchmarks.new_modeling.maturity_replay import METHODS, StudyError, predict, prepare, require
from benchmarks.new_modeling.publication_fields import TABLES
from benchmarks.request_signals import report_fields as rule

PLAN = "da3e1031a68fc31fa5578c2849a36051bbbd95f5"
SCHEDULES = ("scheduled", "one_publication_late")
MODELS = (*METHODS, "trees", "incumbent", "clock_blend")
THREADS = 10


def source_digest():
    h = hashlib.sha256(m2._identity().encode())
    for path in ("benchmarks/new_modeling/publication_fit.py", "benchmarks/new_modeling/publication_replay.py",
                 "benchmarks/new_modeling/publication_fields.py", "docs/product/publication_replay_plan.md", "b311/pooled.py"):
        h.update((source.ROOT / path).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def refit(cases, view):
    latest = training.training_cutoff(stats.FOLDS[-1].train_cutoff)
    old = training.load_legacy(latest)
    table = training.state(cases, source.END)
    features = [training.observed_features(cases, table, lag) for lag in (0, 1)]
    output = {s: np.full((len(view.rows), 4), np.nan) for s in SCHEDULES}
    seconds = 0.0
    assigned = np.zeros(len(view.rows), dtype=bool)
    for i, fold in enumerate(stats.FOLDS):
        test = ((view.dates >= fold.train_cutoff) & (view.dates < fold.test_end)).to_numpy()
        require(test.any() and not assigned[test].any(), "Invalid forecast assignment")
        until = training.training_cutoff(fold.train_cutoff)
        require((view.dates[test] > until).all(), "Training and test dates overlap")
        started = time.perf_counter()
        trees = training.fit(cases, old, features[0], until, THREADS)
        seconds += time.perf_counter() - started
        for key, x in zip(SCHEDULES, features):
            p = training.four_horizons(trees, x.iloc[view.rows[test]].reset_index(drop=True))
            cb.check_curves(p)
            output[key][test] = p
        del trees
        gc.collect()
        assigned[test] = True
        # Progress only, without case statistics or per-window score selection.
        common.say(f"Verified refit {i+1} of {len(stats.FOLDS)} after {time.perf_counter() - started:.1f} seconds.")
    require(assigned.all(), "An opening window was omitted")
    return output, seconds


def service_guard(service, truth, candidate, incumbent):
    """Skip a small cell without letting it hide a regression in another group."""
    safe = True
    assessed = False
    for value in np.unique(service):
        keep = service == value
        n = int(keep.sum())
        if n < 200:
            continue
        if not all(rule.share_is_safe(k, n) for k in truth[keep].sum(axis=0)):
            safe = False
            continue
        assessed = True
        if candidate[keep].mean() > incumbent[keep].mean() * 1.05:
            return "regression"
    return "clear" if assessed and safe else "incomplete"


def evaluate(view, controls, trees):
    scores, pairs, calibration, decision = [], [], [], []
    masks = stats.populations(view)
    windows = stats.blocks_for(view.dates, 14)
    require(set(controls) == set(trees) == set(SCHEDULES), "Missing schedule")
    by_question = {}
    for schedule in SCHEDULES:
        curves = {k: v[:, :4] for k, v in controls[schedule].items()}
        curves["trees"] = trees[schedule]
        curves["incumbent"] = (curves["slot"] + curves["trees"]) / 2
        curves["clock_blend"] = cb.fixed(curves)
        require(set(curves) == set(MODELS), "Unexpected method family")
        for p in curves.values():
            cb.check_curves(p)
        for question, columns in cb.QUESTIONS.items():
            for population in stats.POPS:
                use = masks[question, population]
                truth = view.labels[use][:, columns]
                stats.protect_outcomes(truth)
                info = {"question": question, "population": population, "schedule": schedule, "requests": len(truth)}
                losses = {}
                for name, predictions in curves.items():
                    p = predictions[use][:, columns]
                    losses[name] = stats._loss(p, truth)
                    scores.append({**info, "method": name, "brier": losses[name].mean(),
                                   "verbal_brier": stats._loss(m2.verbal(p), truth).mean()})
                    for j, col in enumerate(columns):
                        gap, ece = stats.calibration(p[:, j], truth[:, j])
                        calibration.append({**info, "method": name, "hours": cb.Q_HOURS[col], "mean_gap": gap, "ece": ece})
                best = min(METHODS, key=lambda key: losses[key].mean())
                candidate = losses["clock_blend"]
                wins = {}
                for opponent in dict.fromkeys([m2.SIMPLE[question], "incumbent", best]):
                    baseline = losses[opponent]
                    improvements = np.bincount(windows[use], weights=candidate - baseline)
                    require(len(improvements) == 8 and (np.bincount(windows[use]) >= rule.SMALL).all(),
                            "Insufficient fold support")
                    wins[opponent] = improvements < 0
                    for days in (7, 14):
                        delta = stats.comparison(baseline, candidate)
                        pairs.append({**info, "opponent": opponent, "block_days": days, "difference": delta["difference"],
                                      "relative_pct": delta["relative_pct"], "windows_improved": int(wins[opponent].sum()),
                                      **stats.intervals(baseline, candidate, stats.blocks_for(view.dates[use], days))})
                if population == "initial_support":
                    guard = service_guard(view.groups["service"][view.rows][use], truth, candidate, losses["incumbent"])
                    both = int((wins[m2.SIMPLE[question]] & wins["incumbent"]).sum())
                    by_question[question, schedule] = (best, guard, both, candidate.mean() <= .95 * losses[best].mean())

    for question in cb.QUESTIONS:
        best, guard, both, ambition = by_question[question, "scheduled"]
        selected = [r for r in pairs if r["population"] == "initial_support" and r["question"] == question
                    and r["block_days"] == 7 and r["opponent"] in (m2.SIMPLE[question], "incumbent")]
        known = [r for r in selected if r["schedule"] == "scheduled"]
        late = [r for r in selected if r["schedule"] == "one_publication_late"]
        require(len(known) == len(late) == 2, "Screen inputs incomplete")
        delayed = all(r["difference"] < 0 for r in late)
        gaps = [r for r in calibration if r["population"] == "initial_support" and r["question"] == question
                and r["schedule"] == "scheduled" and r["method"] == "clock_blend"]
        clear = (guard == "clear" and delayed and both >= 6 and all(r["difference_high"] < 0 for r in known)
                 and next(r["relative_pct"] for r in known if r["opponent"] == "incumbent") <= -2
                 and max(abs(r["mean_gap"]) for r in gaps) <= .05)
        decision.append({"question": question, "simple": best, "both_won_in_windows": both, "service_guard": guard,
                         "improved_under_delay": "yes" if delayed else "no", "ambition": "met" if ambition else "missed",
                         "screen": "independent_study" if clear and question == "8h" else "stop"})
    return {name: pd.DataFrame(rows) for name, rows in (("scores", scores), ("comparisons", pairs),
                                                        ("calibration", calibration), ("decision", decision))}


def provenance(start, seconds, fitting):
    return pd.DataFrame([{"plan": PLAN, "snapshot": source.SNAPSHOT, "development_sha256": source.TABLE_SHA,
                          "code_sha256": source_digest(), "started_utc": start, "seconds": round(seconds, 3),
                          "fit_seconds": round(fitting, 3), "seed": stats.SEED, "draws": stats.DRAWS,
                          "rounds": training.GBM_ROUNDS, "tree_seed": training.SEED, "threads": THREADS,
                          "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                          "lightgbm": lightgbm.__version__}])


def validate(tables):
    require(set(TABLES) == {f"publication_replay/{key}.csv" for key in tables}, "Incomplete M3 output")
    allowed = {"question": set(cb.QUESTIONS), "population": set(stats.POPS), "schedule": set(SCHEDULES),
               "method": set(MODELS), "opponent": {*METHODS, "incumbent"}, "block_days": {7, 14},
               "hours": set(cb.Q_HOURS), "simple": set(METHODS), "ambition": {"met", "missed"},
               "screen": {"stop", "independent_study"}, "service_guard": {"clear", "incomplete", "regression"},
               "improved_under_delay": {"yes", "no"}}
    for key, frame in tables.items():
        name = f"publication_replay/{key}.csv"
        require(len(frame) > 0 and frame.columns.is_unique and set(frame) == set(TABLES[name].fields)
                and fields.REGISTRY.get(name) == TABLES[name] and not frame.isna().any().any(), "Invalid M3 output")
        if key == "provenance":
            item = frame.iloc[0]
            when = datetime.strptime(item.started_utc, "%Y-%m-%dT%H:%M:%SZ").strftime("%Y-%m-%dT%H:%M:%SZ")
            require(0 < item.fit_seconds <= item.seconds < 86400 and
                    provenance(when, item.seconds, item.fit_seconds).equals(frame), "Run metadata is inconsistent")
        else:
            for col in frame:
                if col in allowed:
                    require(frame[col].isin(allowed[col]).all(), "Unknown M3 label")
                else:
                    require(pd.api.types.is_numeric_dtype(frame[col]) and np.isfinite(frame[col]).all(), "Invalid statistic")
            if "requests" in frame:
                require((frame.requests >= rule.SMALL).all() and pd.api.types.is_integer_dtype(frame.requests), "Unsafe support")
        require(not rule.check(name, frame, TABLES), "M3 disclosure guard refused publication")
    require(len(tables["scores"]) == 72 and len(tables["calibration"]) == 144 and len(tables["decision"]) == 2
            and len(tables["comparisons"]) >= 32, "Incomplete schedule comparison")


def run(folder):
    require(not folder.exists(), "A publication replay already exists")
    stats._verify_configuration()
    start = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    before = time.perf_counter()
    initial = source_digest()
    current = source.load_development()
    stats.pilot(current)
    view = prepare(current)
    masks = stats.populations(view)
    stats._check_cohorts(view, masks)
    controls = {name: predict(view, mature=False, days_late=i) for i, name in enumerate(SCHEDULES)}
    use = masks["primary", "initial_support"]
    for method, target in stats.EXPECTED_CONTROL.items():
        score = stats._loss(controls["scheduled"][method][use, 1:4], view.labels[use, 1:4]).mean()
        require(abs(score - target) < 1e-7, "Original counting control mismatch")
    common.say("M3 controls verified. Beginning the first chronological refit.")
    trees, fit_seconds = refit(current, view)
    tables = evaluate(view, controls, trees)
    require(initial == source_digest(), "Study source changed during execution")
    tables["provenance"] = provenance(start, time.perf_counter() - before, fit_seconds)
    validate(tables)
    folder.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        common.write(table.round(9), folder, name)
    common.say("M3 verified aggregate reports saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    try:
        run((common.REPORTS if args.publish else common.OUTPUTS) / "publication_replay")
    except (StudyError, source.DevelopmentDataError) as problem:
        common.say(f"M3 halted. {problem}")
        return 1
    except Exception as problem:
        common.say(f"M3 halted. {type(problem).__name__}. Source details withheld.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
