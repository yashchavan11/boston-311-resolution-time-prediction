"""Run M2 on the pinned cache. Produce reviewed aggregates only, never saved forecasts."""
from __future__ import annotations

import argparse
import hashlib
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy

from benchmarks.new_modeling import clock_blend as cb, common, fields, maturity as stats, maturity_data as source
from benchmarks.new_modeling.clock_blend_fields import TABLES
from benchmarks.new_modeling.maturity_replay import METHODS, StudyError, predict, prepare, require
from benchmarks.request_signals import report_fields as rule

SIMPLE = {"primary": cb.AREA, "8h": cb.CLOCK}
NAMES = (*METHODS, "trees", "incumbent", *cb.CANDIDATES)


def verbal(p):
    """Round once to the nearest tenth, with exact midpoints rounded up."""
    return np.floor(p * 10 + 0.5) / 10


def guard_service_loss(service, y, candidate, original):
    """Report only the screening decision across broad services, never individual cells."""
    checked = False
    for group in np.unique(service):
        use = service == group
        if use.sum() < 200:
            continue
        # Do not compute a subgroup statistic with an unsafe split.
        if not all(rule.share_is_safe(k, use.sum()) for k in y[use].sum(axis=0)):
            return "uncertain"
        checked = True
        if candidate[use].mean() > 1.05 * original[use].mean():
            return "regression"
    return "clear" if checked else "uncertain"


def compare(view, curves, masks):
    require(set(curves) == set(NAMES), "Unclassified models")
    records, paired, reliability, folds, decisions = [], [], [], [], []
    for question, cols in cb.QUESTIONS.items():
        by_population = {}
        for population in stats.POPS:
            mask = masks[question, population]
            dates = view.dates[mask]
            truth = view.labels[mask][:, cols]
            stats.protect_outcomes(truth)
            losses = {}
            for method, curve in curves.items():
                p = curve[mask][:, cols]
                losses[method] = stats._loss(p, truth)
                base = {"question": question, "population": population, "method": method, "requests": len(truth)}
                records.append({**base, "brier": float(losses[method].mean()),
                                "verbal_brier": float(stats._loss(verbal(p), truth).mean()),
                                "optimism_loss": float(((p - truth)**2 * (2 - truth)).mean())})
                for j, col in enumerate(cols):
                    gap, ece = stats.calibration(p[:, j], truth[:, j])
                    reliability.append({**base, "hours": cb.Q_HOURS[col], "mean_gap": gap, "ece": ece,
                                        "verbal_gap": float((verbal(p[:, j]) - truth[:, j]).mean())})
            by_population[population] = losses
            winner = min(METHODS, key=lambda k: losses[k].mean())
            for method in cb.CANDIDATES:
                for opponent in dict.fromkeys((SIMPLE[question], "incumbent", winner)):
                    a, b = losses[opponent], losses[method]
                    for days in (7, 14):
                        pair = stats.comparison(a, b)
                        paired.append({"question": question, "population": population, "method": method, "requests": len(a),
                                       "comparator": opponent, "block_days": days, "difference": pair["difference"],
                                       "relative_pct": pair["relative_pct"],
                                       **stats.intervals(a, b, stats.blocks_for(dates, days))})

        losses = by_population["initial_support"]
        focus = masks[question, "initial_support"]
        strongest = min(METHODS, key=lambda k: losses[k].mean())
        y = view.labels[focus][:, cols]
        if question == "primary":
            for fold, mask in stats._windows(view, focus):
                stats.protect_outcomes(view.labels[mask][:, cols])
                for method in cb.CANDIDATES:
                    b = losses[method][mask[focus]]
                    folds.append({"fold": fold.name, "method": method, "requests": len(b), "brier": float(b.mean()),
                                  "vs_simple": float((b - losses[cb.AREA][mask[focus]]).mean()),
                                  "vs_incumbent": float((b - losses["incumbent"][mask[focus]]).mean())})
        for method in cb.CANDIDATES:
            service_gate = guard_service_loss(view.groups["service"][view.rows][focus], y,
                                              losses[method], losses["incumbent"])
            supported = [v for v in paired if v["method"] == method and v["population"] == "initial_support"
                         and v["question"] == question and v["block_days"] == 7]
            ambitious = losses[method].mean() <= .95 * losses[strongest].mean()
            passes = (losses[method].mean() <= .98 * losses["incumbent"].mean()
                      and all(p["difference_high"] < 0 for p in supported))
            if question == "primary":
                restricted = view.allowed[focus]
                stats.protect_outcomes(y[restricted])
                all_cases = by_population["all"]
                support = [v for v in reliability if v["question"] == question and v["population"] == "initial_support"]
                gaps = lambda name: np.array([abs(v["mean_gap"]) for v in support if v["method"] == name])
                passes = (passes and service_gate == "clear" and method == "clock_blend"
                          and (gaps(method) - gaps("incumbent") <= .01).all()
                          and sum(f["vs_simple"] < 0 and f["vs_incumbent"] < 0 for f in folds if f["method"] == method) >= 6
                          and all_cases[method].mean() <= 1.01 * all_cases["incumbent"].mean()
                          and losses[method][restricted].mean() <= 1.01 * losses["incumbent"][restricted].mean())
            decisions.append({"question": question, "method": method, "strongest_simple": strongest,
                              "ambition": "met" if ambitious else "missed", "broad_service_check": service_gate,
                              "screen": ("explore" if passes else "stop") if method == "clock_blend" else "diagnostic"})
    return {k: pd.DataFrame(t) for k, t in (("scores", records), ("pairs", paired), ("calibration", reliability),
                                            ("folds", folds), ("decision", decisions))}


def _identity():
    digest = hashlib.sha256(stats._fingerprint().encode("ascii"))
    for name in ("docs/product/clock_blend_plan.md", "benchmarks/new_modeling/clock_blend.py",
                 "benchmarks/new_modeling/clock_blend_study.py", "benchmarks/new_modeling/clock_blend_fields.py"):
        digest.update((source.ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def provenance(started, seconds):
    return pd.DataFrame([{"plan": cb.PLAN, "snapshot": source.SNAPSHOT, "development_sha256": source.TABLE_SHA,
                          "e4_sha256": cb.CACHE_SHA, "code_sha256": _identity(), "started_utc": started,
                          "seconds": round(seconds, 3), "seed": stats.SEED, "draws": stats.DRAWS,
                          "python": platform.python_version(), "numpy": np.__version__,
                          "pandas": pd.__version__, "scipy": scipy.__version__}])


def validate(tables):
    require(set(TABLES) == {f"clock_blend/{n}.csv" for n in tables}, "Unexpected M2 report")
    allowed = {"question": set(cb.QUESTIONS), "population": set(stats.POPS), "method": set(NAMES),
               "comparator": {*METHODS, "incumbent"}, "fold": {fold.name for fold in stats.FOLDS},
               "strongest_simple": set(METHODS), "ambition": {"met", "missed"},
               "broad_service_check": {"uncertain", "clear", "regression"},
               "screen": {"stop", "diagnostic", "explore"}, "hours": set(cb.Q_HOURS), "block_days": {7, 14}}
    for name, table in tables.items():
        key = f"clock_blend/{name}.csv"
        require(fields.REGISTRY.get(key) == TABLES[key] and table.columns.is_unique
                and set(table) == set(TABLES[key].fields) and not table.empty and not table.isna().any().any(),
                "Unexpected or incomplete M2 report fields")
        if name == "provenance":
            row = table.iloc[0]
            started = datetime.strptime(row.started_utc, "%Y-%m-%dT%H:%M:%SZ").strftime("%Y-%m-%dT%H:%M:%SZ")
            require(0 < row.seconds < 86400 and table.equals(provenance(started, row.seconds)), "Invalid provenance")
        else:
            for col in table:
                if col in allowed:
                    require(table[col].isin(allowed[col]).all(), "Invalid M2 label")
                else:
                    require(pd.api.types.is_numeric_dtype(table[col]) and np.isfinite(table[col]).all(),
                            "Invalid M2 number")
            if "requests" in table:
                require(pd.api.types.is_integer_dtype(table.requests) and (table.requests >= rule.SMALL).all(),
                        "Unsafe group")
        require(not rule.check(key, table, TABLES), "Disclosure check failed")
    require(len(tables["scores"]) == 44 and len(tables["calibration"]) == 88
            and len(tables["folds"]) == 24 and len(tables["decision"]) == 6, "Incomplete M2 evidence")


def run(folder):
    require(not folder.exists(), "M2 evidence already exists")
    stats._verify_configuration()
    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tic = time.perf_counter()
    cases = source.load_development()
    stats.pilot(cases)
    common.say("M2 early-window alignment passed.")
    view = prepare(cases)
    masks = stats.populations(view)
    stats._check_cohorts(view, masks)
    control, cached = predict(view, mature=False), cb.load_cache(view)
    for method, target in {**stats.EXPECTED_CONTROL, "trees": .11592253963177375,
                           "incumbent": .11498600779500372}.items():
        eligible = masks["primary", "initial_support"]
        p = (control if method in control else cached)[method]
        loss = stats._loss(p[eligible, 1:4], view.labels[eligible, 1:4])
        require(abs(loss.mean() - target) < 1e-7, "Original score mismatch")
    tables = compare(view, cb.all_methods(view, control, cached), masks)
    tables["provenance"] = provenance(started, time.perf_counter() - tic)
    validate(tables)
    folder.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        common.write(table.round(9), folder, name)
    common.say("M2 complete. Only disclosure-checked summaries were saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, action="store_true")
    parser.add_argument("--publish", action="store_true", help="Write local aggregates under reports")
    args = parser.parse_args()
    try:
        run((common.REPORTS if args.publish else common.OUTPUTS) / "clock_blend")
    except (StudyError, source.DevelopmentDataError) as error:
        common.say(f"M2 halted. {error}")
        return 1
    except Exception as error:
        common.say(f"M2 halted. {type(error).__name__}. No input details shown.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
