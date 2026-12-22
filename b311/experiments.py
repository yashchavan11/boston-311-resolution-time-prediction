"""Rolling-origin experiments on development data.

How a fold works
----------------
Pick a training cutoff, say Monday 12 October. Everything is then done as
it would have been done that morning:

* the training table is the as-of view at the cutoff: later cases are
  absent and later closures are hidden, so a case opened on 9 October and
  closed on 15 October is in training as "open for three days so far";
* the model is fitted once and frozen;
* it then forecasts every case opened in the following 14 days. Each
  forecast uses the system state last published before that case was
  opened, which keeps moving forward day by day, as it will in service;
* the forecasts are scored on outcomes known by the end of development.

Repeating this for cutoffs two weeks apart shows how a method behaves as
services arrive in the new system and history accumulates.

Nothing here touches cases opened on or after ``config.FINAL_HOLDOUT_START``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from b311.asof import as_of
from b311.config import FINAL_HOLDOUT_START, HORIZON_DAYS
from b311.evaluate import (
    closed_only_duration_scores, horizon_scores, interval_scores, per_case_brier, restricted_duration_scores,
)
from b311.features import build_features, build_state, daily_cutoffs, feature_names
from b311.snapshot import PROJECT_ROOT
from b311.stats import paired_block_bootstrap, week_blocks
from b311.target import horizon_columns, horizon_labels, median_days, outcome_frame

REPORTS = PROJECT_ROOT / "reports" / "experiments"
OUTPUTS = PROJECT_ROOT / "outputs" / "experiments"
LEDGER = REPORTS / "ledger.jsonl"

PRIMARY_HORIZONS = (1, 3, 7)
TEST_WINDOW_DAYS = 14


@dataclass(frozen=True)
class Fold:
    name: str
    train_cutoff: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(first_cutoff: str = "2026-08-03", last_cutoff: str = "2026-11-09", step_days: int = 14,
               development_end: pd.Timestamp = FINAL_HOLDOUT_START) -> List[Fold]:
    folds = []
    cutoff = pd.Timestamp(first_cutoff)
    while cutoff <= pd.Timestamp(last_cutoff):
        end = min(cutoff + pd.Timedelta(days=TEST_WINDOW_DAYS), development_end)
        folds.append(Fold(cutoff.strftime("%Y-%m-%d"), cutoff, end))
        cutoff += pd.Timedelta(days=step_days)
    return folds


@dataclass
class Prepared:
    """Development cases of one system with their features and final (development-end) outcomes."""

    cases: pd.DataFrame
    features: pd.DataFrame
    outcomes: pd.DataFrame
    labels: pd.DataFrame
    development_end: pd.Timestamp


def prepare(cases: pd.DataFrame, development_end: pd.Timestamp = FINAL_HOLDOUT_START, system: str = "new_system") -> Prepared:
    """Build the development view, the state table and every case's features."""
    if (cases["opened_at"] >= FINAL_HOLDOUT_START).any() and development_end > FINAL_HOLDOUT_START:
        raise ValueError("development_end may not reach into the final holdout")
    dev = as_of(cases[cases["source_system"] == system], development_end).reset_index(drop=True)
    cutoffs = daily_cutoffs(dev["opened_at"].min(), development_end)
    state = build_state(dev, cutoffs, valid_until=development_end)
    requests = pd.DataFrame({"service": dev["service_raw"].astype("object"), "neighborhood": dev["neighborhood"].astype("object"),
                             "opened_at": dev["opened_at"]})
    features = build_features(requests, state)
    outcomes = outcome_frame(dev, development_end)
    labels = horizon_labels(outcomes)
    return Prepared(dev, features, outcomes, labels, development_end)


def fold_data(prep: Prepared, fold: Fold, train_window_days: Optional[int] = None):
    """Training rows with outcomes as known at the cutoff, and test rows with final outcomes."""
    opened = prep.cases["opened_at"]
    train_mask = opened < fold.train_cutoff
    if train_window_days is not None:
        train_mask &= opened >= fold.train_cutoff - pd.Timedelta(days=train_window_days)
    test_mask = (opened >= fold.train_cutoff) & (opened < fold.test_end)
    then = as_of(prep.cases[train_mask], fold.train_cutoff)
    train_outcomes = outcome_frame(then, fold.train_cutoff).reset_index(drop=True)
    train_features = prep.features[train_mask.to_numpy()].reset_index(drop=True)
    test_index = np.flatnonzero(test_mask.to_numpy())
    return train_features, train_outcomes, test_index


ModelFactory = Callable[[], object]


def run_models(prep: Prepared, folds: Sequence[Fold], factories: Dict[str, ModelFactory],
               train_window_days: Dict[str, Optional[int]] | None = None, log=print) -> pd.DataFrame:
    """Fit every model on every fold. Returns one row per (model, test case) with its forecasts."""
    pieces = []
    for fold in folds:
        for name, factory in factories.items():
            window = (train_window_days or {}).get(name)
            train_x, train_y, test_index = fold_data(prep, fold, window)
            if len(test_index) == 0 or len(train_x) < 200:
                continue
            started = time.time()
            model = factory().fit(train_x, train_y)
            test_x = prep.features.iloc[test_index].reset_index(drop=True)
            out = pd.DataFrame({"model": name, "fold": fold.name, "row": test_index})
            if hasattr(model, "predict_cif"):
                cif = model.predict_cif(test_x)
                out = pd.concat([out, horizon_columns(cif)], axis=1)
                out["median_days"] = median_days(cif)
                out["cif"] = list(cif.astype("float32"))
            elif hasattr(model, "predict_horizons"):
                out = pd.concat([out, model.predict_horizons(test_x)], axis=1)
                out["median_days"] = np.nan
            else:
                out["median_days"] = model.predict_days(test_x)
            out["fit_seconds"] = time.time() - started
            out["train_rows"] = len(train_x)
            pieces.append(out)
            log(f"  {fold.name}  {name:28s} train {len(train_x):>7,}  test {len(test_index):>6,}  {time.time() - started:5.1f}s")
    return pd.concat(pieces, ignore_index=True)


def decay_weights(opened: pd.Series, cutoff: pd.Timestamp, half_life_days: float) -> np.ndarray:
    """Weight of each case: 1 for a case opened at the cutoff, one half for each half-life of age."""
    age = (cutoff - opened).dt.total_seconds().to_numpy() / 86400.0
    return np.power(0.5, np.clip(age, 0.0, None) / half_life_days)


def asof_baseline_hazards(prep: Prepared, factory: ModelFactory, min_cases: int = 50, log=print) -> pd.DataFrame:
    """For every development case, the counting model's per-interval chances as of that case's information cutoff.

    Each case gets the curve fitted on what the City had published before
    it was opened, exactly as the daily-refreshed baseline would have
    served it. Used as the starting point of BoostedFromBaseline.
    """
    from b311.features import information_cutoff
    from b311.models import PRIOR_CLOSED, PRIOR_COMPETING
    opened = prep.cases["opened_at"]
    cutoff_of = information_cutoff(opened)
    out = np.full((len(prep.cases), 2 * len(PRIOR_CLOSED)), np.nan)
    started = time.time()
    for cutoff, group in prep.cases.groupby(cutoff_of):
        train_mask = opened < cutoff
        rows = group.index.to_numpy()
        if int(train_mask.sum()) < min_cases:
            continue
        then = as_of(prep.cases[train_mask], cutoff)
        model = factory().fit(prep.features[train_mask.to_numpy()].reset_index(drop=True), outcome_frame(then, cutoff).reset_index(drop=True))
        closed, competing = model.predict_hazards(prep.features.iloc[rows].reset_index(drop=True))
        out[rows, : len(PRIOR_CLOSED)] = closed; out[rows, len(PRIOR_CLOSED):] = competing
    log(f"  as-of baseline chances for {len(prep.cases):,} cases in {time.time() - started:.0f}s")
    return pd.DataFrame(out, columns=PRIOR_CLOSED + PRIOR_COMPETING)


def run_refreshed_daily(prep: Prepared, folds: Sequence[Fold], factory: Optional[ModelFactory], name: str,
                        train_window_days: Optional[int] = None, half_life_days: Optional[float] = None, log=print,
                        fit_at: Optional[Callable] = None, features: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Refit a (cheap) model at every daily data cutoff instead of once per fold.

    This is how a counting baseline would run in service: recomputed each
    time the City's file is refreshed. Each test case is forecast from the
    data published before it was opened.

    ``fit_at(fold, cutoff, train_features, train_outcomes)`` may replace
    ``factory`` when the model needs to know the date, for example to look
    up legacy curves as they stood then. ``features`` may replace the
    prepared feature table when a model reads extra columns.
    """
    from b311.features import information_cutoff
    table = prep.features if features is None else features
    opened = prep.cases["opened_at"]
    cutoff_of = information_cutoff(opened)
    pieces = []
    for fold in folds:
        started = time.time()
        test_mask = (opened >= fold.train_cutoff) & (opened < fold.test_end)
        for cutoff, group in prep.cases[test_mask].groupby(cutoff_of[test_mask]):
            train_mask = opened < cutoff
            if train_window_days is not None:
                train_mask &= opened >= cutoff - pd.Timedelta(days=train_window_days)
            then = as_of(prep.cases[train_mask], cutoff)
            train_x = table[train_mask.to_numpy()].reset_index(drop=True)
            train_y = outcome_frame(then, cutoff).reset_index(drop=True)
            if fit_at is not None:
                model = fit_at(fold, cutoff, train_x, train_y)
            else:
                weights = decay_weights(then["opened_at"], cutoff, half_life_days) if half_life_days else None
                model = factory().fit(train_x, train_y, weights)
            rows = group.index.to_numpy()
            cif = model.predict_cif(table.iloc[rows].reset_index(drop=True))
            out = pd.DataFrame({"model": name, "fold": fold.name, "row": rows})
            out = pd.concat([out, horizon_columns(cif)], axis=1)
            out["median_days"] = median_days(cif); out["cif"] = list(cif.astype("float32"))
            out["fit_seconds"] = 0.0; out["train_rows"] = int(train_mask.sum())
            pieces.append(out)
        log(f"  {fold.name}  {name:28s} refreshed daily  {time.time() - started:5.1f}s")
    return pd.concat(pieces, ignore_index=True)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score(prep: Prepared, predictions: pd.DataFrame, horizons: Sequence[float] = HORIZON_DAYS) -> Dict[str, pd.DataFrame]:
    """Score every model: per horizon, per fold, and durations."""
    by_horizon, by_fold, durations = [], [], []
    for name, pred in predictions.groupby("model", sort=False):
        rows = pred["row"].to_numpy()
        labels = prep.labels.iloc[rows].reset_index(drop=True)
        outcomes = prep.outcomes.iloc[rows].reset_index(drop=True)
        pred = pred.reset_index(drop=True)
        if "closed_within_7d" in pred and pred["closed_within_7d"].notna().any():
            table = horizon_scores(pred, labels, horizons); table.insert(0, "model", name); by_horizon.append(table)
            for fold, part in pred.groupby("fold", sort=False):
                t = horizon_scores(part.reset_index(drop=True), labels.iloc[part.index].reset_index(drop=True), horizons)
                t.insert(0, "fold", fold); t.insert(0, "model", name); by_fold.append(t)
        if pred["median_days"].notna().any() or "cif" in pred:
            for tau in (7.0, 30.0):
                r = restricted_duration_scores(pred["median_days"].to_numpy(), outcomes, tau)
                r.update(model=name, kind=f"restricted_to_{int(tau)}d_all_cases"); durations.append(r)
            c = closed_only_duration_scores(pred["median_days"].to_numpy(), outcomes)
            c.update(model=name, kind="closed_cases_only_not_live_accuracy"); durations.append(c)
            if "cif" in pred and pred["cif"].notna().all():
                cif = np.vstack(pred["cif"].to_numpy())
                for tau in (7.0, 30.0):
                    i = interval_scores(cif, outcomes, tau); i.update(model=name, kind=f"range_10_to_90_within_{int(tau)}d"); durations.append(i)
    return {
        "by_horizon": pd.concat(by_horizon, ignore_index=True) if by_horizon else pd.DataFrame(),
        "by_fold": pd.concat(by_fold, ignore_index=True) if by_fold else pd.DataFrame(),
        "durations": pd.DataFrame(durations),
    }


def primary_metric(prep: Prepared, predictions: pd.DataFrame, horizons: Sequence[float] = PRIMARY_HORIZONS) -> pd.DataFrame:
    """Mean Brier score over the primary horizons, on cases whose answers are all known."""
    rows = []
    for name, pred in predictions.groupby("model", sort=False):
        if "closed_within_7d" not in pred or pred["closed_within_7d"].isna().all():
            continue
        labels = prep.labels.iloc[pred["row"].to_numpy()].reset_index(drop=True)
        loss = per_case_brier(pred.reset_index(drop=True), labels, horizons)
        known = ~np.isnan(loss)
        rows.append({"model": name, "cases": int(known.sum()), "primary_brier": float(loss[known].mean())})
    return pd.DataFrame(rows)


def compare(prep: Prepared, predictions: pd.DataFrame, model: str, reference: str,
            horizons: Sequence[float] = PRIMARY_HORIZONS) -> Dict[str, float]:
    """Paired difference in the primary metric between two models, with a week-block interval."""
    a = predictions[predictions["model"] == model].set_index("row")
    b = predictions[predictions["model"] == reference].set_index("row")
    common = a.index.intersection(b.index)
    labels = prep.labels.iloc[common].reset_index(drop=True)
    la = per_case_brier(a.loc[common].reset_index(drop=True), labels, horizons)
    lb = per_case_brier(b.loc[common].reset_index(drop=True), labels, horizons)
    known = ~np.isnan(la) & ~np.isnan(lb)
    blocks = week_blocks(prep.cases["opened_at"].iloc[common].reset_index(drop=True))[known]
    out = paired_block_bootstrap(la[known], lb[known], blocks)
    out.update(model=model, reference=reference, relative_change_pct=100 * out["difference"] / float(lb[known].mean()))
    return out


def segment_scores(prep: Prepared, predictions: pd.DataFrame, model: str, by: str, horizon: int = 7, min_cases: int = 50) -> pd.DataFrame:
    """Brier score and calibration gap of one model within segments (service, neighborhood, month, ...)."""
    pred = predictions[predictions["model"] == model].reset_index(drop=True)
    rows = pred["row"].to_numpy()
    y = prep.labels.iloc[rows][f"closed_within_{horizon}d"].to_numpy()
    p = pred[f"closed_within_{horizon}d"].to_numpy()
    if by == "month":
        segment = prep.cases["opened_at"].iloc[rows].dt.to_period("M").astype(str).to_numpy()
    else:
        segment = prep.cases[by].iloc[rows].astype("object").fillna("unknown").to_numpy()
    frame = pd.DataFrame({"segment": segment, "y": y, "p": p})
    frame = frame[frame["y"].notna()]
    frame["sq"] = (frame["p"] - frame["y"]) ** 2
    out = frame.groupby("segment").agg(cases=("y", "size"), observed_share=("y", "mean"), mean_forecast=("p", "mean"), brier=("sq", "mean")).reset_index()
    out["forecast_minus_observed"] = out["mean_forecast"] - out["observed_share"]
    return out[out["cases"] >= min_cases].sort_values("cases", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

def git_revision() -> Dict[str, object]:
    def run(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain", "--untracked-files=no"))}


def record(entry: Dict[str, object], ledger: Path = LEDGER) -> None:
    """Append one experiment to the ledger (one JSON object per line)."""
    ledger.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(entry)
    entry.setdefault("recorded_at_utc", pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"))
    entry.setdefault("code", git_revision())
    entry.setdefault("features_hash", hashlib.sha256(",".join(feature_names()).encode()).hexdigest()[:12])
    with open(ledger, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, default=str) + "\n")
