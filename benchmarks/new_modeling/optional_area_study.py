"""M5. Evaluate asking for a neighborhood without changing the question or the cohort."""
from __future__ import annotations

import argparse
import hashlib
import platform
import time
from datetime import datetime, timezone

import lightgbm
import numpy as np
import pandas as pd

from benchmarks.new_modeling import clock_blend as cb, common, maturity as stats, maturity_data as data
from benchmarks.new_modeling import optional_area as model, time_exposure_study as m4
from benchmarks.new_modeling.maturity_replay import StudyError, prepare, require
from benchmarks.request_signals import common as output, report_fields as rule
from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, SETTING, Table, stat

BASE = {"question": KEY, "population": KEY, "area": KEY, "requests": COUNT}
EFFECT = ("difference", "relative_pct", "difference_low", "difference_high", "relative_low_pct", "relative_high_pct")
TABLES = {
    "scores": Table({**BASE, "method": KEY, "brier": stat("requests"), "worded_brier": stat("requests")}),
    "calibration": Table({**BASE, "method": KEY, "hours": SETTING, "gap": stat("requests"), "ece": stat("requests")}),
    "paired": Table({**BASE, "method": KEY, "control": KEY, "block_days": SETTING, "blocks": OTHER,
                     "folds_better": OTHER, "worded_difference": stat("requests"),
                     **{field: stat("requests") for field in EFFECT}}),
    "decision": Table({"question": KEY, "area": KEY, "best_simple": KEY, "ambition": KEY, "area_screen": KEY}),
    "provenance": Table({"plan": KEY, "input": KEY, "source": KEY, "snapshot": KEY, "seed": SETTING,
                         "draws": SETTING, "minute_step": SETTING, "started_utc": OTHER, "elapsed_seconds": OTHER,
                         "fit_seconds": OTHER, "numpy": OTHER, "lightgbm": OTHER, "pandas": OTHER, "python": OTHER}),
}
CANDIDATE = "exposure_clock"
BOTH = "same_filings_with_vs_without_area"
SAME = "unspecified_area"
MODES = (*model.SIMPLE.keys(), BOTH)
CONTROL = "incumbent"
EXPECTED_M4 = {
    ("primary", "all"): .115725678,
    ("primary", "initial_support"): .115906241, ("8h", "initial_support"): .148646561,
    ("8h", "all"): .150290639,
}


def verify_controls(view, masks, controls, *, original_trees=None, original_exposure=None):
    reference = m4.published()
    for q, columns in cb.QUESTIONS.items():
        for pop in stats.POPS:
            mask = masks[q, pop]
            y = view.labels[mask][:, columns]
            def score(p):
                return stats._loss(p[mask][:, columns], y).mean()
            for name in model.METHODS:
                expected = reference.loc[q, pop, "scheduled", name]
                require(int(mask.sum()) == expected.requests and abs(score(controls[model.WITH][name]) - expected.brier) < 1e-9,
                        "Counting baseline differs from M3")
            if original_exposure is not None and (q, pop) in EXPECTED_M4:
                require(abs(score(original_exposure) - EXPECTED_M4[q, pop]) < 1e-9, "Exposure replay differs from M4")
            if original_trees is not None:
                expected = reference.loc[q, pop, "scheduled", "trees"].brier
                require(abs(score(original_trees) - expected) < 1e-6, "Publication refit differs from M3")


def evaluate(view, masks, curves):
    records, pairs, gaps, decisions = [], [], [], []
    require(set(curves) == set(model.SIMPLE), "Missing information set")
    for q, columns in cb.QUESTIONS.items():
        for pop in stats.POPS:
            use = masks[q, pop]
            truth = view.labels[use][:, columns]
            stats.protect_outcomes(truth)
            if len(columns) > 1:
                stats.protect_outcomes(np.diff(truth, axis=1))
            if pop == "initial_support":
                stats.protect_outcomes(view.labels[masks[q, "all"] & ~use][:, columns])
            dates = view.dates[use]
            folds = stats.blocks_for(dates, 14)
            require(len(np.bincount(folds)) == 8 and min(np.bincount(folds)) >= rule.SMALL, "Insufficient fold evidence")
            info = {"question": q, "population": pop, "requests": int(use.sum())}
            raw, words, best = {}, {}, {}

            def compare(area, name, opponent, method_a, method_b):
                a, b = raw[method_a], raw[method_b]
                measures = stats.comparison(a, b)
                improved = int((np.bincount(folds, weights=b - a) < 0).sum())
                for days in (7, 14):
                    pairs.append({**info, "area": area, "method": name, "control": opponent, "block_days": days,
                                  "folds_better": improved, "difference": measures["difference"],
                                  "worded_difference": (words[method_b] - words[method_a]).mean(),
                                  "relative_pct": measures["relative_pct"],
                                  **stats.intervals(a, b, stats.blocks_for(dates, days))})

            for area, methods in curves.items():
                require(set(methods) == {*model.SIMPLE[area], CANDIDATE, CONTROL}, "Unexpected method panel")
                for method, p in methods.items():
                    cb.check_curves(p)
                    estimate = p[use][:, columns]
                    loss = raw[area, method] = stats._loss(estimate, truth)
                    worded = words[area, method] = stats._loss(model.phrase_midpoint(estimate), truth)
                    record = {**info, "method": method, "area": area}
                    records.append({**record, "brier": loss.mean(), "worded_brier": worded.mean()})
                    for j, col in enumerate(columns):
                        gap, ece = stats.calibration(estimate[:, j], truth[:, j])
                        gaps.append({**record, "hours": cb.Q_HOURS[col], "gap": gap, "ece": ece})
                best[area] = min(model.SIMPLE[area], key=lambda k: raw[area, k].mean())
                for opponent in (best[area], CONTROL):
                    compare(area, CANDIDATE, opponent, (area, opponent), (area, CANDIDATE))
            for name in (CANDIDATE, CONTROL):
                compare(BOTH, name, SAME, (model.WITHOUT, name), (model.WITH, name))
            if pop == "initial_support":
                direct = next(r for r in pairs if r["question"] == q and r["population"] == pop
                              and r["area"] == BOTH and r["method"] == CANDIDATE and r["block_days"] == 7)
                pass_area = (q == "8h" and direct["relative_pct"] <= -1 and direct["difference_high"] < 0
                             and direct["folds_better"] >= 6 and direct["worded_difference"] < 0)
                for area in model.SIMPLE:
                    meets = raw[area, CANDIDATE].mean() <= .95 * raw[area, best[area]].mean()
                    decisions.append({"question": q, "area": area, "best_simple": best[area],
                                      "ambition": "met" if meets else "missed",
                                      "area_screen": ("optional" if pass_area else "stop") if q == "8h" else "descriptive"})
    return {name: pd.DataFrame(df) for name, df in (("scores", records), ("paired", pairs),
                                                    ("calibration", gaps), ("decision", decisions))}


def identity():
    h = hashlib.sha256(m4.source_hash().encode("ascii"))
    for f in ("docs/product/optional_area_plan.md", "benchmarks/new_modeling/optional_area.py",
              "benchmarks/new_modeling/optional_area_study.py", "benchmarks/new_modeling/publication_fit.py"):
        h.update((data.ROOT / f).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def provenance(started, elapsed, fit):
    return pd.DataFrame([{"plan": model.PLAN, "snapshot": data.SNAPSHOT, "input": data.TABLE_SHA, "source": identity(),
                          "started_utc": started, "elapsed_seconds": round(elapsed, 3), "fit_seconds": round(fit, 3),
                          "seed": stats.SEED, "draws": stats.DRAWS, "minute_step": model.STEP,
                          "numpy": np.__version__, "pandas": pd.__version__, "python": platform.python_version(),
                          "lightgbm": lightgbm.__version__}])


def validate(tables):
    require(set(tables) == set(TABLES), "Incomplete M5 tables")
    names = {k for values in model.SIMPLE.values() for k in values}
    permitted = {"question": set(cb.QUESTIONS), "population": set(stats.POPS), "area": set(MODES),
                 "method": names | {CONTROL, CANDIDATE}, "best_simple": names, "hours": set(cb.Q_HOURS),
                 "control": names | {SAME, CONTROL}, "block_days": {7, 14}, "ambition": {"missed", "met"},
                 "area_screen": {"descriptive", "optional", "stop"}}
    sizes = {"scores": 68, "calibration": 136, "paired": 48, "decision": 4, "provenance": 1}
    for key, table in tables.items():
        require(len(table) == sizes[key] and table.columns.is_unique and not table.isna().any().any()
                and set(table) == set(TABLES[key].fields), "M5 fields or panel size changed")
        if key == "provenance":
            item = table.iloc[0]
            label = datetime.strptime(item.started_utc, "%Y-%m-%dT%H:%M:%SZ").strftime("%Y-%m-%dT%H:%M:%SZ")
            require(0 < item.fit_seconds <= item.elapsed_seconds < 86400 and
                    table.equals(provenance(label, item.elapsed_seconds, item.fit_seconds)), "M5 provenance mismatch")
        else:
            for column in table:
                if column in permitted:
                    require(table[column].isin(permitted[column]).all(), "Unexpected M5 group")
                else:
                    require(pd.api.types.is_numeric_dtype(table[column]) and np.isfinite(table[column]).all(),
                            "Unsafe M5 measurement")
            if "requests" in table:
                require(pd.api.types.is_integer_dtype(table.requests) and (table.requests >= rule.SMALL).all(), "Small group")
        require(not rule.check(key, table, TABLES), "M5 disclosure guard failed")


def run(folder):
    require(not folder.exists(), "M5 evidence already exists")
    start = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    begin, source = time.perf_counter(), identity()
    stats._verify_configuration()
    cases = data.load_development()
    stats.pilot(cases)
    query = model.five_minutes(cases)
    pilot = prepare(cases, pilot=True)
    early, _ = model.count_models(cases, pilot, query)
    for area in model.SIMPLE:
        require(set(early[area]) == {*model.SIMPLE[area], CANDIDATE}, "Incomplete pilot")
    common.say("M5 pilot passed with and without neighborhood.")
    view = prepare(cases)
    masks = stats.populations(view)
    stats._check_cohorts(view, masks)
    methods, original = model.count_models(cases, view, query)
    verify_controls(view, masks, methods, original_exposure=original)
    common.say("M5 original clock and simple controls verified. Beginning matched refits.")
    trees, fit = model.tree_models(cases, view, query, methods)
    verify_controls(view, masks, methods, original_trees=trees, original_exposure=original)
    require(source == identity(), "M5 implementation changed during the replay")
    tables = evaluate(view, masks, methods)
    tables["provenance"] = provenance(start, time.perf_counter() - begin, fit)
    validate(tables)
    folder.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        output.write(table.round(9), folder, name, spec=TABLES[name])
    common.say("M5 completed with checked summaries only.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    try:
        run(common.ROOT / ("reports" if args.publish else "outputs") / "optional_area")
    except (StudyError, data.DevelopmentDataError) as exc:
        common.say(f"M5 halted. {exc}")
        return 1
    except Exception as exc:
        common.say(f"M5 halted. {type(exc).__name__}. Input details withheld.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
