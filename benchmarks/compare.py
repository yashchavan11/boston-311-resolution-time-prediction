"""Walk forward over invented requests. No City data, saved predictions or remote inputs.

Run from the repository root with python -I -B benchmarks/compare.py
The printed JSON is a deterministic software demonstration. A lower score
on this fixture does not select a model for Boston.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from b311.asof import as_of
from b311.config import HEADLINE_HORIZONS
from b311.features import build_features, build_state, information_cutoff
from b311.recipes import FittedModel, RECIPES, check_curves, fit_counting
from b311.release import service_options
from b311.schema import NEW_SYSTEM
from b311.target import horizon_columns, horizon_labels, outcome_frame
from b311.training import counting_inputs, fit_recipe
from tests.synthetic import new_row, stamp
from tests.worlds import two_system_world


WINDOW = pd.Timestamp("2026-08-03")
END = WINDOW + pd.Timedelta(weeks=8)
OBSERVED = END + pd.Timedelta(days=8)
FIRST = pd.Timestamp("2026-05-04")
ROUNDS = 40
SEED = 311
RESAMPLES = 4000
CONTROL = "curve_daily_time_slot"
CANDIDATE = "blend_slot_curve_joint_gbm"
BASES = ("overall_curve", "service_curve_daily", CONTROL)
ARMS = (*BASES, "gbm_joint_flag", CANDIDATE)
DAYS = tuple(HEADLINE_HORIZONS)
LABEL = "Invented requests only. No estimates of Boston performance."


def require(valid, message):
    if not valid:
        raise ValueError(message)


def extra_rows():
    """A noisy daily cycle, weekend effect, one changing regime and competing exits.

    The existing two-system fixture also has fast, slow and cold-start services.
    Use these public category names only to exercise the production mappings.
    The mechanisms and event times below are invented.
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for day in pd.date_range(FIRST, OBSERVED, inclusive="left"):
        for service, scale in (("Street Light Outage", 95.), ("Missed Waste Pick-up", 19.),
                               ("Illegal Graffiti", 120.)):
            for _ in range(12):
                opening = day + pd.Timedelta(minutes=int(rng.integers(6 * 60, 22 * 60)))
                place = rng.choice(["Allston", "Dorchester", "Jamaica Plain"])
                multiplier = (1.8 if opening.weekday() >= 5 else 1.) * (1.3 if opening.hour >= 16 else .9)
                if day >= WINDOW + pd.Timedelta(weeks=4) and service == "Street Light Outage":
                    multiplier *= 1.6
                draw = rng.uniform()
                reason = "" if draw < .12 else "Transitioned" if draw < .22 else "Resolved"
                delay = rng.exponential(10. if reason == "Transitioned" else scale * multiplier)
                exit_time = opening + pd.Timedelta(minutes=max(1, round(60 * delay)))
                if exit_time >= OBSERVED:
                    reason = ""
                rows.append(new_row(f"BCS-{1_000_000 + len(rows):08d}", stamp(opening),
                                    stamp(exit_time) if reason else "", closure_reason=reason,
                                    service_name=service, case_topic=service, neighborhood=place))
    return rows


def generated_history():
    with tempfile.TemporaryDirectory(prefix="example-history-") as scratch:
        cases = two_system_world(Path(scratch), new_start=str(FIRST + pd.Timedelta(hours=10)),
                                 new_days=(OBSERVED - FIRST).days, legacy_days=1150,
                                 extra_new_rows=extra_rows())
    require(cases["case_key"].is_unique, "Each invented filing needs one distinct key")
    return cases


def filing_inputs(cohort):
    """Only public inputs enter the query. Neighborhood is optional and omitted here."""
    return pd.DataFrame({"service": cohort.service_raw.astype("object"),
                         "opened_at": cohort.opened_at.dt.floor("5min"),
                         "neighborhood": None}, index=cohort.index)


def daily_forecast(history, query, cutoff, trees):
    """Daily counts use exactly the same past as the tree's operational features."""
    require((information_cutoff(query.opened_at) == cutoff).all(), "Publication not available")
    require(list(query.columns) == ["service", "opened_at", "neighborhood"], "Unexpected input")
    require(query.neighborhood.isna().all(), "The default does not supply an area")
    view = as_of(history, cutoff).reset_index(drop=True)
    state = build_state(view, [cutoff], valid_until=cutoff)
    x = build_features(query.reset_index(drop=True), state, live=True)
    y = outcome_frame(view, cutoff)
    inputs = counting_inputs(view)
    estimators = {name: FittedModel(RECIPES[name], fit_counting(RECIPES[name].counting, inputs, y))
                  for name in BASES}
    estimators["gbm_joint_flag"] = FittedModel(RECIPES["gbm_joint_flag"], trees=trees)
    estimators[CANDIDATE] = FittedModel(RECIPES[CANDIDATE], estimators[CONTROL].counting, trees)
    result = {}
    for name in ARMS:
        cif = estimators[name].predict_cif(x)
        check_curves(cif)
        result[name] = horizon_columns(cif, horizons=DAYS).to_numpy()
    require(np.allclose(result[CANDIDATE], (result[CONTROL] + result["gbm_joint_flag"]) / 2,
                        rtol=0, atol=1e-12), "Unequal blend weights")
    supported = {s["name"] for s in service_options(state, cutoff) if s["status"] == "supported"}
    return result, query.service.isin(supported).to_numpy()


def forecast(cases):
    """Refit every other Sunday. Build all forecasts before taking evaluation labels."""
    require(cases.case_key.notna().all() and cases.case_key.is_unique, "Duplicate or missing filing key")
    current = cases.loc[cases.source_system == NEW_SYSTEM].reset_index(drop=True)
    include = (current.opened_at >= WINDOW) & (current.opened_at < END)
    cohort = current.loc[include].reset_index(drop=True)
    query = filing_inputs(cohort)
    known = information_cutoff(query.opened_at)
    week = ((cohort.opened_at - WINDOW).dt.days // 7).to_numpy()
    require(set(week) == set(range(8)), "Incomplete calendar")
    issued = np.zeros(len(cohort), dtype=bool)
    initial = np.zeros_like(issued)
    predictions = {arm: np.full((len(cohort), len(DAYS)), np.nan) for arm in ARMS}
    for fold in range(4):
        start = WINDOW + pd.Timedelta(weeks=fold * 2)
        training_cutoff = information_cutoff(pd.Series([start])).iloc[0]
        model, info = fit_recipe(CANDIDATE, cases, training_cutoff, seed=SEED, n_rounds=ROUNDS)
        require(info["legacy_cases"] > 0 and info["new_system_cases"] > 0, "Expected both systems")
        in_fold = week // 2 == fold
        for cutoff, members in known[in_fold].groupby(known[in_fold]):
            ix = members.index
            require(training_cutoff <= cutoff and not issued[ix].any(), "Incorrect timing or duplicate forecast")
            values, supported = daily_forecast(current, query.loc[ix], cutoff, model.trees)
            for name in ARMS:
                predictions[name][ix] = values[name]
            issued[ix], initial[ix] = True, supported
    require(issued.all(), "Missing forecast")
    return cohort, predictions, week, initial


def checked_truth(cohort):
    outcome = outcome_frame(cohort, OBSERVED)
    require((outcome.follow_up_days > max(DAYS)).all(), "Insufficient follow-up for a common cohort")
    return horizon_labels(outcome, DAYS).to_numpy()


def validate_panel(truth, predictions, weeks):
    require(len(truth) == len(weeks) and truth.shape == (len(weeks), len(DAYS)), "Misaligned outcomes")
    require(set(weeks) == set(range(8)), "Missing time block")
    require(set(predictions) == set(ARMS), "All forecasts required")
    require(np.isin(truth, [0, 1]).all() and (np.diff(truth, axis=1) >= 0).all(), "Invalid outcomes")
    for p in predictions.values():
        require(p.shape == truth.shape, "Mismatched predictions")
        check_curves(p)


def paired_interval(difference, weeks, block_weeks):
    """Request-weighted paired resampling, including unequal block sizes."""
    require(block_weeks in (1, 2), "Unexpected calendar partition")
    require(set(weeks) == set(range(8)) and np.isfinite(difference).all(), "Incomplete blocks")
    block = weeks // block_weeks
    n = 8 // block_weeks
    count = np.bincount(block, minlength=n)
    total = np.bincount(block, weights=difference, minlength=n)
    require(len(difference) == len(weeks) and np.all(count > 0) and len(count) == n, "Incomplete blocks")
    draw = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
    means = total[draw].sum(axis=1) / count[draw].sum(axis=1)
    return np.quantile(means, [.025, .975]).round(6).tolist()


def score(truth, predictions, weeks):
    validate_panel(truth, predictions, weeks)
    losses = {name: ((values - truth) ** 2).mean(axis=1) for name, values in predictions.items()}
    delta = losses[CANDIDATE] - losses[CONTROL]
    metrics = {}
    for name, p in predictions.items():
        metrics[name] = {
            "mean_brier": round(float(losses[name].mean()), 6),
            "brier_by_horizon": ((p - truth) ** 2).mean(axis=0).round(6).tolist(),
            "mean_forecast_minus_observed": (p - truth).mean(axis=0).round(6).tolist(),
        }
    return {"models": metrics, "blend_minus_time_slot": {
        "difference": round(float(delta.mean()), 6),
        "weekly_interval": paired_interval(delta, weeks, 1),
        "fortnight_interval": paired_interval(delta, weeks, 2),
    }}


def run():
    cohort, predictions, weeks, initial = forecast(generated_history())
    truth = checked_truth(cohort)
    require(initial.any() and not initial.all(), "The example must include unsupported services")
    # No support-specific outcome or per-service breakdown is exported.
    require(min(int(initial.sum()), int((~initial).sum())) >= 11, "Small group")
    return {
        "scope": LABEL, "seed": SEED, "horizons_days": list(DAYS), "rounds": ROUNDS,
        "refit_every_days": 14, "resamples": RESAMPLES, "cohort_size": len(truth),
        "initial_support_fraction": round(float(initial.mean()), 3),
        "all_filings": score(truth, predictions, weeks),
        "initially_supported": score(truth[initial], {k: v[initial] for k, v in predictions.items()}, weeks[initial]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare with the checked-in synthetic example")
    args = parser.parse_args()
    result = run()
    if args.verify:
        saved = json.loads((ROOT / "benchmarks" / "invented.json").read_text(encoding="utf-8"))
        if result != saved:
            raise SystemExit("Synthetic reference differs. Review the environment and source before updating it.")
        print("Verified five methods on both synthetic populations, including paired time-block intervals.")
    else:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
