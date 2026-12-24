"""M1. Measure the effect of excluding incomplete risk intervals.

From the worktree root, python -m benchmarks.new_modeling.maturity --development
writes a new private aggregate run. Add --publish to create the study tables under
reports instead. Nothing is overwritten. The first-window control is mandatory.
See docs/product/maturity_plan.md for the hypothesis and fixed comparisons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

from b311.experiments import make_folds
from benchmarks.new_modeling import common, fields
from benchmarks.new_modeling import maturity_data as data
from benchmarks.new_modeling.maturity_fields import TABLES
from benchmarks.new_modeling.maturity_replay import HOUR, HOURS, MAIN, METHODS, PRIMARY, Study, StudyError, predict, prepare, require
from benchmarks.request_signals import report_fields as rule

PLAN_COMMIT = "cfa1c6c1ede0948072523be9cd7bf75931fde1eb"
SEED, DRAWS = 20261224, 4000
QUESTIONS = {"primary": PRIMARY, "8h": (0,), "30d": (4,)}
# The overlapping post-restriction groups were withheld before any table
# was released. See docs/product/maturity_reporting.md. No new denominator
# dimensions are introduced alongside the historical reports.
POPS = ("all", "initial_support")
FOLDS = make_folds()
# The initial-support, seven-day cohort, from reports/request_signals/baselines/scores.csv.
# Reference values only verify alignment of the original accounting. No saved forecasts.
EXPECTED_CONTROL = {
    "service": 0.11645532907289916, "service_recent": 0.11641937717177496,
    "slot": 0.11592479011564374, "slot_neighborhood": 0.1151210836032162,
    "slot_neighborhood_recent": 0.1150602622276385, "day_kind_part_neighborhood": 0.11527545674369909,
}


def _verify_configuration() -> None:
    floor = json.loads((data.ROOT / "b311" / "release_floor.json").read_text(encoding="utf-8"))
    require(floor["limited_services"] == ["Illegal Graffiti"] and floor["forecasts_released"] is True
            and floor["longest_horizon_days"] == 30 and floor["labelled_horizons"] == [30],
            "Study release assumptions have changed")
    require(len(FOLDS) == 8 and FOLDS[0].train_cutoff == pd.Timestamp("2026-08-03")
            and FOLDS[-1].test_end == data.END
            and all(f.test_end - f.train_cutoff == pd.Timedelta(days=14) for f in FOLDS)
            and all(a.test_end == b.train_cutoff for a, b in zip(FOLDS, FOLDS[1:])), "Study folds have changed")
    require(all(fields.REGISTRY.get(k) == v for k, v in TABLES.items()), "Study fields are not registered")


def _loss(predictions: np.ndarray, truth: np.ndarray) -> np.ndarray:
    require(predictions.shape == truth.shape and predictions.ndim == 2 and len(truth) > 0
            and np.isfinite(predictions).all() and np.isfinite(truth).all(), "Incomplete paired predictions")
    return np.mean((predictions - truth) ** 2, axis=1)


def pilot(cases: pd.DataFrame) -> None:
    """Stop before the full comparison on a broken cohort, schedule or reconstruction."""
    view = prepare(cases, pilot=True)
    require(len(view.rows) == 6618 and int(view.supported.sum()) == 6429, "Pilot cohort mismatch")
    control = predict(view, mature=False)
    # The first two-week fold is entirely mature. These two control scores are
    # published to five places in e4_strategies/primary_metric_by_fold.csv.
    for name, expected in (("service", 0.11361), ("slot", 0.11273)):
        score = _loss(control[name][:, PRIMARY], view.labels[:, PRIMARY]).mean()
        require(abs(score - expected) <= 0.000005, "Pilot counting score mismatch")
    # Confirm that the new accounting operates on the same requests before
    # committing resources to the full replay. Do not select on this result.
    mature = predict(view, mature=True, main_only=True)
    require(mature[MAIN].shape == control[MAIN].shape, "Pilot predictions do not align")
    _loss(mature[MAIN][:, PRIMARY], view.labels[:, PRIMARY])


def populations(view: Study) -> dict[tuple[str, str], np.ndarray]:
    result = {}
    for question, columns in QUESTIONS.items():
        mature = np.isfinite(view.labels[:, columns]).all(axis=1)
        result[question, "all"] = mature
        result[question, "initial_support"] = mature & view.supported
    return result


def _check_cohorts(view: Study, masks: dict) -> None:
    expected = {"primary": (57721, 45827), "8h": (62902, 50328), "30d": (42751, 37203)}
    require(len(view.rows) == 63012 and len(np.unique(view.rows)) == len(view.rows), "Window alignment failed")
    for question, pair in expected.items():
        require(tuple(int(masks[question, p].sum()) for p in POPS) == pair, "Eligible cohort mismatch")
    # Exact prior populations, including horizons that are only checked here.
    # See request_signals/reconciliation/paired_by_horizon.csv and paired_by_fold.csv.
    prior = list(masks.values())
    for hours, expected_sizes in ((4, (62977, 50385)), (24, (62522, 49981)),
                                  (72, (61062, 48708)), (336, (53200, 43110))):
        eligible = view.opened[view.rows] + hours * HOUR < data.END_UTC.value
        groups = [eligible, eligible & view.supported]
        require(tuple(int(group.sum()) for group in groups) == expected_sizes, "Previous horizon cohort mismatch")
        prior.extend(groups)
    folds = _windows(view, masks["primary", "initial_support"])
    require(tuple(int(mask.sum()) for _, mask in folds) == (6429, 7015, 7821, 5993, 5532, 4987, 5333, 2717),
            "Previous supported fold mismatch")
    protect_overlap(prior + [mask for _, mask in folds])


def _windows(view: Study, focus: np.ndarray) -> list:
    return [(f, focus & ((view.dates >= f.train_cutoff) & (view.dates < f.test_end)).to_numpy()) for f in FOLDS]


def protect_overlap(masks: list[np.ndarray]) -> None:
    """Refuse a list of published counts if even its membership atoms are small.

    Every request gets a bit for each count that includes it. All set arithmetic
    on the released membership totals can only combine whole atoms. No group
    can be isolated by subtraction down to a nonzero count below the floor.
    """
    require(0 < len(masks) <= 32, "Invalid report group classification")
    bits = np.zeros(len(masks[0]), dtype="uint32")
    for i, mask in enumerate(masks):
        require(mask.dtype == bool and mask.shape == bits.shape, "Misaligned study groups")
        bits[mask] |= 1 << i
    _, sizes = np.unique(bits, return_counts=True)
    require((sizes >= rule.SMALL).all(), "Overlapping groups would expose a small count")


def protect_outcomes(y: np.ndarray) -> None:
    """No group or binary answer with an unsafe numerator or complement."""
    require(y.ndim == 2 and len(y) >= rule.SMALL and np.isin(y, [0, 1]).all(), "Unsafe or missing outcome group")
    for n in y.sum(axis=0):
        require(rule.share_is_safe(n, len(y)), "Unsafe outcome split")


def blocks_for(dates: pd.Series, block_days: int) -> np.ndarray:
    require(block_days in (7, 14), "Invalid block length")
    return ((dates.dt.normalize() - FOLDS[0].train_cutoff).dt.days // block_days).to_numpy(dtype="int64")


def comparison(control: np.ndarray, mature: np.ndarray) -> dict:
    require(control.ndim == 1 and control.shape == mature.shape and np.isfinite(control).all() and np.isfinite(mature).all()
            and len(control) >= rule.SMALL and control.mean() > 0, "Invalid paired comparison")
    difference = float((mature - control).mean())
    return {"control_brier": float(control.mean()), "mature_brier": float(mature.mean()),
            "difference": difference, "relative_pct": 100 * difference / float(control.mean())}


def intervals(control: np.ndarray, mature: np.ndarray, block: np.ndarray) -> dict:
    """Recompute the paired difference AND its denominator within each draw."""
    require(control.shape == mature.shape == block.shape and control.ndim == 1
            and np.isfinite(control).all() and np.isfinite(mature).all() and np.isfinite(block).all(),
            "Misaligned or missing block data")
    _, index = np.unique(block, return_inverse=True)
    count = np.bincount(index)
    base = np.bincount(index, weights=control)
    changes = np.bincount(index, weights=mature - control)
    require(len(count) >= 2 and (count >= rule.SMALL).all() and (base > 0).all(), "Insufficient independent time groups")
    picks = np.random.default_rng(SEED).integers(0, len(count), size=(DRAWS, len(count)))
    deltas = changes[picks].sum(axis=1)
    absolute = np.quantile(deltas / count[picks].sum(axis=1), [0.025, 0.975])
    relative = np.quantile(100 * deltas / base[picks].sum(axis=1), [0.025, 0.975])
    return {"blocks": len(count), "difference_low": absolute[0], "difference_high": absolute[1],
            "relative_low_pct": relative[0], "relative_high_pct": relative[1]}


def calibration(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Mean signed error and ten-band ECE, never returning any band cells."""
    require(len(p) >= rule.SMALL and p.shape == y.shape and np.isfinite(p).all()
            and np.isin(y, [0, 1]).all() and (p >= 0).all() and (p <= 1 + 1e-12).all(), "Invalid calibration cohort")
    residual = p - y
    band = np.digitize(p, np.linspace(0.0, 1.0, 11)[1:-1])
    ece = np.abs(np.bincount(band, weights=residual)).sum() / len(y)
    return float(residual.mean()), float(ece)


def build_reports(view: Study, control: dict, mature: dict, delayed: tuple[dict, dict]) -> dict[str, pd.DataFrame]:
    masks = populations(view)
    focus = masks["primary", "initial_support"]
    windows = _windows(view, focus)
    protect_overlap([*masks.values(), *(m for _, m in windows)])
    require(set(control) == set(mature) == set(METHODS) and all(set(p) == {MAIN} for p in delayed),
            "Comparison methods are not paired")
    rows, gaps, by_fold = [], [], []
    for (question, population), mask in masks.items():
        columns = QUESTIONS[question]
        truth = view.labels[mask][:, columns]
        protect_outcomes(truth)
        dates = view.dates[mask]
        first = {name: _loss(p[mask][:, columns], truth) for name, p in control.items()}
        second = {name: _loss(p[mask][:, columns], truth) for name, p in mature.items()}
        strongest = min(first, key=lambda method: first[method].mean())

        def compare(name, a, b, days, availability, best, baseline):
            rows.append({
                "population": population, "question": question, "method": name, "availability": availability,
                "block_days": days, "requests": len(truth), **comparison(a, b),
                **intervals(a, b, blocks_for(dates, days)), "strongest_control": best,
                "vs_strongest_control_pct": 100 * (float(b.mean()) / float(baseline.mean()) - 1),
            })

        for name in METHODS:
            compare(name, first[name], second[name], 7, "scheduled", strongest, first[strongest])
            for j, column in enumerate(columns):
                a, b = control[name][mask, column], mature[name][mask, column]
                gap_a, ece_a = calibration(a, truth[:, j])
                gap_b, ece_b = calibration(b, truth[:, j])
                gaps.append({"population": population, "horizon_hours": HOURS[column], "method": name, "requests": len(truth),
                             "control_gap": gap_a, "mature_gap": gap_b, "control_ece": ece_a, "mature_ece": ece_b})

        if question == "primary" and population == "initial_support":
            compare(MAIN, first[MAIN], second[MAIN], 14, "scheduled", strongest, first[strongest])
            a, b = [_loss(p[MAIN][mask][:, columns], truth) for p in delayed]
            compare(MAIN, a, b, 7, "one_day_late", MAIN, a)

    for fold, mask in windows:
        y = view.labels[mask][:, PRIMARY]
        protect_outcomes(y)
        a, b = [_loss(p[MAIN][mask][:, PRIMARY], y) for p in (control, mature)]
        by_fold.append({"fold": fold.name, "requests": len(y), **comparison(a, b)})
    return {"comparisons": pd.DataFrame(rows), "folds": pd.DataFrame(by_fold), "calibration": pd.DataFrame(gaps)}


def passes_screen(tables: dict[str, pd.DataFrame]) -> bool:
    pairs = tables["comparisons"]
    primary = pairs[(pairs.method == MAIN) & (pairs.question == "primary") & (pairs.block_days == 7)
                    & (pairs.availability == "scheduled")].set_index("population")
    target = primary.loc["initial_support"]
    gaps = tables["calibration"]
    check = gaps[(gaps.method == MAIN) & (gaps.population == "initial_support") & gaps.horizon_hours.isin([24, 72, 168])]
    require(len(check) == 3 and len(tables["folds"]) == 8, "Incomplete promotion screen")
    # Coverage is fixed by construction. No prediction may be missing on the common cases.
    return bool(target.relative_pct <= -1 and target.difference_high < 0
                and (tables["folds"].difference < 0).sum() >= 6
                and (check.mature_gap.abs() - check.control_gap.abs() <= 0.01).all()
                and primary.loc["all", "relative_pct"] <= 1)


def _fingerprint() -> str:
    paths = (
        "benchmarks/new_modeling/maturity.py", "benchmarks/new_modeling/maturity_data.py",
        "benchmarks/new_modeling/maturity_fields.py", "benchmarks/new_modeling/maturity_replay.py",
        "benchmarks/new_modeling/common.py", "benchmarks/request_signals/common.py",
        "benchmarks/request_signals/report_fields.py", "b311/features.py", "b311/config.py", "b311/asof.py",
        "b311/clock.py", "b311/experiments.py", "b311/models.py", "b311/target.py",
        "docs/product/maturity_plan.md", "docs/product/maturity_reporting.md",
    )
    digest = hashlib.sha256()
    for name in paths:
        digest.update(name.encode("utf-8") + b"\x00")
        digest.update((data.ROOT / name).read_bytes().replace(b"\r\n", b"\n") + b"\x00")
    return digest.hexdigest()


def _provenance(start: str, seconds: float, passed: bool) -> pd.DataFrame:
    return pd.DataFrame([{
        "study": "M1", "plan_commit": PLAN_COMMIT, "code_sha256": _fingerprint(),
        "snapshot": data.SNAPSHOT, "build": data.BUILD, "table_sha256": data.TABLE_SHA,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "pyarrow": pa.__version__,
        "resamples": DRAWS, "seed": SEED, "started_at_utc": start, "elapsed_seconds": round(seconds, 2),
        "primary_screen": "advance" if passed else "stop",
    }])


def check_reports(tables: dict[str, pd.DataFrame]) -> None:
    """Check the entire collection in memory. Nothing is written on a failure."""
    require({f"maturity/{k}.csv" for k in tables} == set(TABLES), "Unexpected maturity tables")
    allowed = {
        "population": set(POPS), "question": set(QUESTIONS), "method": set(METHODS), "strongest_control": set(METHODS),
        "fold": {f.name for f in FOLDS}, "availability": {"scheduled", "one_day_late"},
        "horizon_hours": set(HOURS), "block_days": {7, 14},
    }
    expected_sizes = {"comparisons": 38, "folds": 8, "calibration": 60, "provenance": 1}
    for key, table in tables.items():
        name = f"maturity/{key}.csv"
        spec = TABLES[name]
        require(table.columns.is_unique and set(table.columns) == set(spec.fields) and fields.REGISTRY.get(name) == spec,
                "Unexpected maturity report fields")
        require(len(table) == expected_sizes[key] and not table.isna().any().any(), "Incomplete maturity report")
        if key == "provenance":
            row = table.iloc[0]
            parsed = datetime.strptime(row.started_at_utc, "%Y-%m-%dT%H:%M:%SZ")
            expected = _provenance(parsed.strftime("%Y-%m-%dT%H:%M:%SZ"), float(row.elapsed_seconds), passes_screen(tables))
            require(0 <= row.elapsed_seconds < 86400 and table.equals(expected), "Invalid study provenance")
        else:
            for column in table:
                if column in allowed:
                    require(table[column].isin(allowed[column]).all(), "Unrecognized group or method")
                else:
                    require(pd.api.types.is_numeric_dtype(table[column]) and np.isfinite(table[column]).all(),
                            "Invalid study statistic")
            require(pd.api.types.is_integer_dtype(table.requests) and (table.requests >= rule.SMALL).all(),
                    "Insufficient support for a published statistic")
        require(not rule.check(name, table, TABLES), "Disclosure check rejected the maturity report")


def run(folder: Path) -> None:
    require(not folder.exists(), "A study run already exists")
    _verify_configuration()
    start = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tic = time.perf_counter()
    cases = data.load_development()
    pilot(cases)
    common.say("M1 opening-window controls passed. Starting the full chronological comparison.")
    view = prepare(cases)
    masks = populations(view)
    _check_cohorts(view, masks)
    control = predict(view, mature=False)
    eligible = masks["primary", "initial_support"]
    for name, expected in EXPECTED_CONTROL.items():
        score = _loss(control[name][eligible][:, PRIMARY], view.labels[eligible][:, PRIMARY]).mean()
        require(abs(score - expected) < 1e-7, "Historical control failed to reproduce")
    mature = predict(view, mature=True)
    delayed = tuple(predict(view, mature=choice, days_late=1, main_only=True) for choice in (False, True))
    tables = build_reports(view, control, mature, delayed)
    tables["provenance"] = _provenance(start, time.perf_counter() - tic, passes_screen(tables))
    check_reports(tables)
    folder.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        common.write(table.round(9), folder, name)
    common.say("M1 complete. Verified aggregate tables written.")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true", required=True)
    parser.add_argument("--publish", action="store_true", help="Create the reviewed study tables in the local reports folder")
    opts = parser.parse_args(argv)
    folder = (common.REPORTS if opts.publish else common.OUTPUTS) / "maturity"
    try:
        run(folder)
    except (StudyError, data.DevelopmentDataError) as exc:
        common.say(f"M1 stopped. {exc}.")
        return 1
    except Exception:
        common.say("M1 stopped. Unexpected input, computation or output failure. No source details shown.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
