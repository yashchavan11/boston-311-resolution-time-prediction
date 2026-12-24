"""M4. One incremental exposure study with a first-window checkpoint and no saved forecasts.

From the research worktree use python -m benchmarks.new_modeling.time_exposure_study --development.
By default the output is in the ignored tree. Add --publish for local aggregate tables instead.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pyarrow as pa

from benchmarks.new_modeling import clock_blend as cb, clock_blend_study as m2
from benchmarks.new_modeling import common, maturity as stats, maturity_data as data
from benchmarks.new_modeling import time_exposure as model
from benchmarks.new_modeling.maturity_replay import METHODS, StudyError, predict, prepare, require
from benchmarks.new_modeling.publication_replay import service_guard
from benchmarks.new_modeling.time_exposure_fields import TABLES
from benchmarks.request_signals import common as output, report_fields as rule

CLOCK = model.CLOCK
NEW = (CLOCK, model.PLAIN, model.ROTATED, model.BLEND)
M3 = ("incumbent", "clock_blend")
KEYS = ["question", "population", "schedule"]
M3_FOLDER = common.REPORTS / "publication_replay"
SCORES_SHA = "c5f0a233c87d691d0ddea5784c700786fb2c48b1c9effe9f2a34cb38899bf957"
PROVENANCE_SHA = "efa3687086136af6cd7c4448b075da2ac275f0cc08c326a8e01a498efaadc389"
PLAN_SHA = "c70f6bf705cb4f7c97776bccd3aa1b88cdef2c021b5cbf892f5c1cf514a3bb5a"
PUBLISHED_N = {("primary", "all"): 57721, ("primary", "initial_support"): 45827,
               ("8h", "all"): 62902, ("8h", "initial_support"): 50328}


def _read_verified(path, digest):
    content = path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(content).hexdigest() == digest, "M4 reference fingerprint mismatch")
    return content


def source_hash():
    h = hashlib.sha256(m2._identity().encode("ascii"))
    names = ("benchmarks/new_modeling/time_exposure.py", "benchmarks/new_modeling/time_exposure_study.py",
             "benchmarks/new_modeling/time_exposure_fields.py", "benchmarks/new_modeling/publication_replay.py",
             "docs/product/time_exposure_plan.md")
    for name in names:
        h.update(name.encode("utf-8") + b"\x00")
        h.update((data.ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def published():
    """No M3 forecast or tree enters this study, only two pinned aggregate files."""
    meta = pd.read_csv(io.BytesIO(_read_verified(M3_FOLDER / "provenance.csv", PROVENANCE_SHA)))
    require(len(meta) == 1 and meta.snapshot.iloc[0] == data.SNAPSHOT and meta.development_sha256.iloc[0] == data.TABLE_SHA,
            "M3 provenance mismatch")
    table = pd.read_csv(io.BytesIO(_read_verified(M3_FOLDER / "scores.csv", SCORES_SHA)))
    require(len(table) == 72 and set(table) == {*KEYS, "method", "requests", "brier", "verbal_brier"}
            and not table.duplicated(KEYS + ["method"]).any(), "M3 panel mismatch")
    return table.set_index(KEYS + ["method"])


def controls_for(view, masks, reference) -> dict:
    """Regenerate all simple forecasts, checking the complete M3 comparison surface."""
    result = {}
    for lag, schedule in enumerate(model.SCHEDULES):
        curves = {name: p[:, :4] for name, p in predict(view, mature=False, days_late=lag).items()}
        require(set(curves) == set(METHODS), "Missing counting methods")
        for name, curve in curves.items():
            cb.check_curves(curve)
            for q, columns in cb.QUESTIONS.items():
                for population in stats.POPS:
                    use = masks[q, population]
                    truth = view.labels[use][:, columns]
                    expected = reference.loc[q, population, schedule, name]
                    p = curve[use][:, columns]
                    require(expected.requests == len(p) == PUBLISHED_N[q, population]
                            and abs(stats._loss(p, truth).mean() - expected.brier) < 1e-9
                            and abs(stats._loss(m2.verbal(p), truth).mean() - expected.verbal_brier) < 1e-9,
                            "Historical control did not reproduce")
        result[schedule] = curves
    return result


def _pilot(view):
    first = (view.dates < stats.FOLDS[0].test_end).to_numpy()
    require(int(first.sum()) == 6618 and int(view.supported[first].sum()) == 6429, "Pilot coverage changed")

    def check(values):
        require(set(values) == set(model.SCHEDULES), "Missing pilot schedule")
        for models in values.values():
            require(set(models) == set(NEW) - {model.BLEND}, "Missing pilot method")
            for prediction in models.values():
                cb.check_curves(prediction)
                for columns in cb.QUESTIONS.values():
                    y = view.labels[first][:, columns]
                    stats.protect_outcomes(y)
                    stats._loss(prediction[:, columns], y)
        common.say("M4 first chronological window passed. Continuing with unchanged settings.")
    return first, check


def _score(view, mask, forecasts, columns, group, scores, calibration):
    truth = view.labels[mask][:, columns]
    stats.protect_outcomes(truth)
    if len(columns) > 1:
        stats.protect_outcomes(np.diff(truth, axis=1))
    losses = {}
    for name, curve in forecasts.items():
        prediction = curve[mask][:, columns]
        losses[name] = stats._loss(prediction, truth)
        scores.append({**group, "method": name, "brier": losses[name].mean(),
                       "verbal_brier": stats._loss(m2.verbal(prediction), truth).mean()})
        for i, col in enumerate(columns):
            gap, ece = stats.calibration(prediction[:, i], truth[:, i])
            calibration.append({**group, "method": name, "hours": model.HORIZONS[col], "mean_gap": gap, "ece": ece})
    return losses


def evaluate(view, masks, controls, estimates, reference):
    """Only estimates computed in this invocation have paired uncertainty."""
    require(set(controls) == set(estimates) == set(model.SCHEDULES), "Missing publication schedule")
    for q, cols in cb.QUESTIONS.items():
        full, supported = masks[q, "all"], masks[q, "initial_support"]
        require(not (supported & ~full).any(), "Unsupported cohort nesting")
        remainder = view.labels[full & ~supported][:, cols]
        if len(remainder):
            stats.protect_outcomes(remainder)
            if len(cols) > 1:
                stats.protect_outcomes(np.diff(remainder, axis=1))
    scores, calibration, paired, aggregate, checks = [], [], [], [], {}
    for schedule in model.SCHEDULES:
        methods = {**controls[schedule], **estimates[schedule]}
        require(set(methods) == set(METHODS) | (set(NEW) - {model.BLEND}), "Unexpected model set")
        # Use exposure in the tree position of the prespecified fixed blend.
        methods[model.BLEND] = cb.fixed({**methods, "trees": methods[CLOCK]})
        for p in methods.values():
            cb.check_curves(p)
        for q, columns in cb.QUESTIONS.items():
            for pop in stats.POPS:
                use = masks[q, pop]
                group = {"question": q, "population": pop, "schedule": schedule, "requests": int(use.sum())}
                losses = _score(view, use, methods, columns, group, scores, calibration)
                strongest = min(METHODS, key=lambda method: losses[method].mean())
                windows = stats.blocks_for(view.dates[use], 14)
                require(len(np.bincount(windows)) == 8 and (np.bincount(windows) >= rule.SMALL).all(),
                        "Incomplete chronological fold support")
                wins = {}
                candidate = losses[CLOCK]
                for opponent in dict.fromkeys([m2.SIMPLE[q], strongest, model.PLAIN, model.ROTATED]):
                    base = losses[opponent]
                    gains = np.bincount(windows, weights=candidate - base)
                    wins[opponent] = gains < 0
                    effect = stats.comparison(base, candidate)
                    for days in (7, 14):
                        ci = stats.intervals(base, candidate, stats.blocks_for(view.dates[use], days))
                        paired.append({**group, "opponent": opponent, "block_days": days, "difference": effect["difference"],
                                       "relative_pct": effect["relative_pct"], "windows_improved": int(wins[opponent].sum()), **ci})
                for name in NEW:
                    for opponent in M3:
                        previous = reference.loc[q, pop, schedule, opponent]
                        require(previous.requests == len(candidate) and 0 < previous.brier <= 1,
                                "Historical aggregate cohort mismatch")
                        delta = losses[name].mean() - previous.brier
                        aggregate.append({**group, "method": name, "m3_method": opponent, "m3_brier": previous.brier,
                                          "difference": delta, "relative_pct": 100 * delta / previous.brier})
                if pop == "initial_support" and schedule == "scheduled":
                    guard = service_guard(view.groups["service"][view.rows][use], view.labels[use][:, columns],
                                          candidate, losses[m2.SIMPLE[q]])
                    both = int((wins[m2.SIMPLE[q]] & wins[model.PLAIN]).sum())
                    checks[q] = (strongest, guard, both, candidate.mean() <= 0.95 * losses[strongest].mean())

    decisions = []
    for q in cb.QUESTIONS:
        strongest, guard, both, ambition = checks[q]
        frozen = [row for row in paired if row["question"] == q and row["population"] == "initial_support"
                  and row["block_days"] == 7 and row["opponent"] in (m2.SIMPLE[q], model.PLAIN)]
        primary = [row for row in frozen if row["schedule"] == "scheduled"]
        delayed = [row for row in frozen if row["schedule"] == "one_publication_late"]
        require(len(primary) == len(delayed) == 2, "Missing primary comparison")
        on_delay = all(row["difference"] < 0 for row in delayed)
        gaps = [row["mean_gap"] for row in calibration if row["method"] == CLOCK and row["question"] == q
                and row["population"] == "initial_support" and row["schedule"] == "scheduled"]
        advance = (q == "8h" and both >= 6 and on_delay and guard == "clear" and max(abs(g) for g in gaps) <= 0.05
                   and all(row["difference_high"] < 0 for row in primary)
                   and next(row["relative_pct"] for row in primary if row["opponent"] == m2.SIMPLE[q]) <= -2)
        decisions.append({"question": q, "simple": m2.SIMPLE[q], "strongest": strongest, "windows_improved_against_both": both,
                          "service_guard": guard, "improved_under_delay": "yes" if on_delay else "no",
                          "ambition": "met" if ambition else "missed", "screen": "independent study" if advance else "stop"})
    return {key: pd.DataFrame(records) for key, records in (
        ("scores", scores), ("calibration", calibration), ("paired", paired),
        ("m3_aggregate_only", aggregate), ("decision", decisions))}


def provenance(start, elapsed, exposure):
    return pd.DataFrame([{
        "study": "M4", "plan": model.PLAN, "snapshot": data.SNAPSHOT, "input_sha256": data.TABLE_SHA,
        "m3_aggregates_sha256": SCORES_SHA, "source_sha256": source_hash(), "started_utc": start,
        "elapsed_seconds": round(elapsed, 3), "exposure_seconds": round(exposure, 3),
        "draws": stats.DRAWS, "seed": stats.SEED, "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pa.__version__,
    }])


def validate(tables):
    require(set(tables) == set(TABLES), "Unregistered evidence")
    allowed = {
        "question": set(cb.QUESTIONS), "population": set(stats.POPS), "schedule": set(model.SCHEDULES),
        "method": {*METHODS, *NEW}, "m3_method": set(M3), "opponent": {*METHODS, model.PLAIN, model.ROTATED},
        "hours": set(model.HORIZONS), "block_days": {7, 14}, "simple": set(METHODS), "strongest": set(METHODS),
        "service_guard": {"clear", "incomplete", "regression"}, "improved_under_delay": {"yes", "no"},
        "ambition": {"met", "missed"}, "screen": {"stop", "independent study"},
    }
    distinct = {"scores": ["method"], "calibration": ["method", "hours"], "paired": ["opponent", "block_days"],
                "m3_aggregate_only": ["method", "m3_method"]}
    for name, table in tables.items():
        require(table.columns.is_unique and set(table) == set(TABLES[name].fields)
                and not table.isna().any().any() and len(table) > 0, "Unknown or incomplete report fields")
        if name == "provenance":
            row = table.iloc[0]
            start = datetime.strptime(row.started_utc, "%Y-%m-%dT%H:%M:%SZ").strftime("%Y-%m-%dT%H:%M:%SZ")
            require(0 < row.exposure_seconds <= row.elapsed_seconds < 86400
                    and table.equals(provenance(start, row.elapsed_seconds, row.exposure_seconds)),
                    "M4 provenance mismatch")
        else:
            for column in table:
                if column in allowed:
                    require(table[column].isin(allowed[column]).all(), "Unrecognized report category")
                else:
                    require(pd.api.types.is_numeric_dtype(table[column]) and np.isfinite(table[column]).all(),
                            "Invalid aggregate statistic")
            if name in distinct:
                expected = [PUBLISHED_N[q, p] for q, p in zip(table.question, table.population)]
                require(pd.api.types.is_integer_dtype(table.requests) and np.array_equal(table.requests, expected)
                        and not table.duplicated(KEYS + distinct[name]).any(), "New or duplicate report cohort")
                if name == "calibration":
                    require(((table.question == "8h") == (table.hours == 8)).all(), "Invalid scoring horizon")
                if name == "m3_aggregate_only":
                    require(table.method.isin(NEW).all(), "Unexpected aggregate comparison")
        require(not rule.check(name, table, TABLES), "M4 disclosure check failed")
    require(len(tables["scores"]) == 80 and len(tables["calibration"]) == 160
            and len(tables["m3_aggregate_only"]) == 64 and len(tables["decision"]) == 2
            and tables["decision"].question.is_unique, "Incomplete study")
    for key, scores in tables["scores"].groupby(KEYS):
        q, population, schedule = key
        expected = {m2.SIMPLE[q], model.PLAIN, model.ROTATED,
                    scores[scores.method.isin(METHODS)].set_index("method").brier.idxmin()}
        pairs = tables["paired"]
        matched = pairs[(pairs.question == q) & (pairs.population == population) & (pairs.schedule == schedule)]
        require(len(matched) == 2 * len(expected) and set(matched.opponent) == expected,
                "Incorrect paired comparison family")


def run(folder):
    require(not folder.exists(), "M4 evidence already exists")
    _read_verified(data.ROOT / "docs/product/time_exposure_plan.md", PLAN_SHA)
    stats._verify_configuration()
    start = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tic = time.perf_counter()
    identity = source_hash()
    reference = published()
    cases = data.load_development()
    stats.pilot(cases)
    view = prepare(cases)
    masks = stats.populations(view)
    stats._check_cohorts(view, masks)
    controls = controls_for(view, masks, reference)
    common.say("M4 historical controls verified. Beginning the first chronological exposure window.")
    fit_start = time.perf_counter()
    estimates = model.forecast(cases, view, first_window=_pilot(view))
    fit_seconds = time.perf_counter() - fit_start
    tables = evaluate(view, masks, controls, estimates, reference)
    require(source_hash() == identity, "M4 implementation changed during execution")
    tables["provenance"] = provenance(start, time.perf_counter() - tic, fit_seconds)
    validate(tables)
    folder.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        output.write(table.round(9), folder, name, spec=TABLES[name])
    common.say("M4 verified. Only aggregate tables were written.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", required=True)
    parser.add_argument("--publish", action="store_true", help="Write local aggregates under reports")
    args = parser.parse_args(argv)
    try:
        run((common.ROOT / ("reports" if args.publish else "outputs")) / "time_exposure")
    except (StudyError, data.DevelopmentDataError) as exc:
        common.say(f"M4 stopped. {exc}")
        return 1
    except Exception:
        common.say("M4 stopped. Source, computation or reporting failure. No input values shown.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
