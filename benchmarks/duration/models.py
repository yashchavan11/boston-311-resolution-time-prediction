"""The regression contenders of the duration benchmark.

Both give a number of days for a request. They differ in which cases they
learn from, and that difference is the point of the benchmark.

ClosedCaseRegressor
    The original study's method, on the inputs that exist when a resident
    asks. It keeps the study's recipe: learn only from cases that closed
    within 90 days, predict the logarithm of the duration, minimise the
    absolute error, CatBoost with the published settings. A case that is
    still open, or that left by a hand-off, teaches it nothing. Its answer
    is the typical duration *of a case that closes*.

    Adapted, not copied: the study's 99 inputs included the queue a case
    was routed to, the department, the reporting channel and coordinates.
    None of those is known when a resident asks, and the study's category
    averages saw each row's own outcome. Here the inputs are the product's
    (issue type, neighborhood, clock, published state of the system), and
    CatBoost builds its own category statistics in a way that keeps a
    row's outcome out of its own inputs. Every family of the study's
    features has a counterpart among the product's inputs: its category
    averages (recent mean log duration and closing shares per service),
    its velocity (closures in the last 7 and 28 days), its backlog (open
    cases now) and its workload (arrivals in the last 7 and 28 days).

CappedTimeRegressor
    The strong regression baseline. It keeps the regression framing and
    fixes what regression can fix: it learns from every case whose first
    ``cap_days`` days are known at the training date, and its target is
    the time to closure capped at ``cap_days``. A case still open after
    the cap, or handed off, has the cap as its target. Three boosted
    models give a low, middle and high estimate (pinball loss), a fourth
    gives the average (squared error). The low-to-high range is widened or
    narrowed on the newest quarter of new-system cases until it covers
    what it promises (conformalized quantile regression, Romano et al.
    2019). It uses LightGBM with the settings of the survival trees, so
    the only difference from those trees is the question the trees are
    asked.

Neither class changes anything in ``b311``. The survival ensemble and the
counting baseline are run through the release code as it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from b311.features import CATEGORICAL_FEATURES
from b311.models import DEFAULT_GBM, _encode, _learn_categories, capped_days
from b311.pooled import LEGACY_FLAG
from b311.target import CLOSED

# The settings of the published result (scripts/09_improvement_experiments.py, Experiment 1; reproduced in
# benchmarks/original_study/reproduce_headline.py). The study's early stopping never triggered: every run used all 1,000 rounds.
STUDY_CATBOOST = dict(iterations=1000, depth=8, learning_rate=0.05, l2_leaf_reg=3.0, loss_function="MAE")
STUDY_MAX_DAYS = 90.0


def _lightgbm_params(objective: str, seed: int, threads: int, **extra) -> dict:
    """The settings of the survival trees (b311.models.DEFAULT_GBM) for a single-output objective, made repeatable across thread counts."""
    params = dict(DEFAULT_GBM, seed=seed, bagging_seed=seed, feature_fraction_seed=seed, num_threads=threads, deterministic=True, force_col_wise=True)
    params.pop("num_class", None)
    params["objective"] = objective
    params.update(extra)
    return params


@dataclass
class ClosedCaseRegressor:
    """Days to closure, learned from cases that closed. The original study's method on today's inputs."""

    library: str = "catboost"                    # "catboost" (the study's) or "lightgbm" (to separate the method from the library)
    max_days: float = STUDY_MAX_DAYS             # the study dropped cases that took longer
    matured_days: Optional[float] = None         # if set, learn only from cases opened at least this long before the training date
    n_rounds: Optional[int] = None               # defaults: 1,000 for CatBoost (the study's), 400 for LightGBM (the survival trees')
    seed: int = 42
    threads: int = 8
    feature_columns: Optional[List[str]] = None
    categories: Dict[str, List[str]] = field(default_factory=dict)
    model: object = None
    trained_rows: int = 0
    rows_offered: int = 0

    def training_rows(self, outcomes: pd.DataFrame) -> np.ndarray:
        """The study's population rule, applied to what is known at the training date."""
        keep = (outcomes["state"].to_numpy() == CLOSED) & (outcomes["time_days"].to_numpy() <= self.max_days)
        if self.matured_days is not None:
            keep &= outcomes["follow_up_days"].to_numpy() >= self.matured_days
        return keep

    def fit(self, features: pd.DataFrame, outcomes: pd.DataFrame) -> "ClosedCaseRegressor":
        keep = self.training_rows(outcomes)
        self.rows_offered, self.trained_rows = int(len(outcomes)), int(keep.sum())
        self.feature_columns = list(features.columns)
        target = np.log1p(outcomes["time_days"].to_numpy(dtype="float64")[keep])
        if self.library == "catboost":
            from catboost import CatBoostRegressor, Pool

            frame = features[keep].copy()
            cat_columns = [c for c in CATEGORICAL_FEATURES if c in frame.columns]
            for column in cat_columns:
                frame[column] = frame[column].astype(str)
            settings = dict(STUDY_CATBOOST, random_seed=self.seed, verbose=0, thread_count=self.threads)
            if self.n_rounds is not None:
                settings["iterations"] = self.n_rounds
            self.model = CatBoostRegressor(**settings)
            self.model.fit(Pool(frame, target, cat_features=cat_columns))
        elif self.library == "lightgbm":
            import lightgbm as lgb

            self.categories = _learn_categories(features[keep])
            encoded = _encode(features[keep], self.categories)
            data = lgb.Dataset(encoded, label=target, categorical_feature=list(self.categories))
            self.model = lgb.train(_lightgbm_params("regression_l1", self.seed, self.threads), data, num_boost_round=self.n_rounds or 400)
        else:
            raise ValueError(f"unknown library {self.library!r}")
        return self

    def predict_days(self, features: pd.DataFrame) -> np.ndarray:
        frame = features[self.feature_columns]
        if self.library == "catboost":
            frame = frame.copy()
            for column in [c for c in CATEGORICAL_FEATURES if c in frame.columns]:
                frame[column] = frame[column].astype(str)
            raw = self.model.predict(frame)
        else:
            raw = self.model.predict(_encode(frame, self.categories))
        return np.clip(np.expm1(raw), 0.0, None)


@dataclass
class CappedTimeRegressor:
    """Low, middle, high and average estimates of the time to closure capped at ``cap_days``, learned from every case old enough."""

    cap_days: float = 30.0
    low: float = 0.1
    high: float = 0.9
    n_rounds: int = 400
    calibration_share: float = 0.25
    min_calibration_rows: int = 200
    seed: int = 42
    threads: int = 8
    feature_columns: Optional[List[str]] = None
    categories: Dict[str, List[str]] = field(default_factory=dict)
    middle_model: object = None
    average_model: object = None
    range_models: Dict[float, object] = field(default_factory=dict)
    start: float = 0.0
    range_start: float = 0.0
    adjustment_log: float = 0.0
    coverage_before_adjustment: float = float("nan")
    trained_rows: int = 0
    range_rows: int = 0
    calibration_rows: int = 0
    rows_offered: int = 0

    def _quantile_model(self, encoded: pd.DataFrame, target: np.ndarray, rows: np.ndarray, alpha: float, start: float):
        """One pinball-loss model. It starts from the overall median: starting a high quantile at the cap would leave it stuck there
        (see b311.models.QuantileGBM, which found this the hard way)."""
        import lightgbm as lgb

        params = _lightgbm_params("quantile", self.seed, self.threads, alpha=alpha, metric="quantile", boost_from_average=False)
        data = lgb.Dataset(encoded.iloc[rows], label=target[rows], categorical_feature=list(self.categories), init_score=np.full(len(rows), start))
        return lgb.train(params, data, num_boost_round=self.n_rounds)

    def fit(self, features: pd.DataFrame, outcomes: pd.DataFrame) -> "CappedTimeRegressor":
        import lightgbm as lgb

        y = capped_days(outcomes, self.cap_days)                       # missing where the first cap_days days are not yet known: calendar only
        usable = np.flatnonzero(~np.isnan(y))
        self.rows_offered, self.trained_rows = int(len(outcomes)), int(len(usable))
        self.feature_columns = list(features.columns)
        self.categories = _learn_categories(features.iloc[usable])
        encoded = _encode(features, self.categories)
        target = np.log1p(y)

        # Point estimates learn from every usable case.
        self.start = float(np.median(target[usable]))
        self.middle_model = self._quantile_model(encoded, target, usable, 0.5, self.start)
        mean_data = lgb.Dataset(encoded.iloc[usable], label=y[usable], categorical_feature=list(self.categories))
        self.average_model = lgb.train(_lightgbm_params("regression", self.seed, self.threads), mean_data, num_boost_round=self.n_rounds)

        # The range holds back the newest quarter of usable new-system cases and is adjusted on them.
        follow_up = outcomes["follow_up_days"].to_numpy(dtype="float64")
        is_new = features[LEGACY_FLAG].to_numpy() < 0.5 if LEGACY_FLAG in features.columns else np.ones(len(features), dtype=bool)
        new_usable = usable[is_new[usable]]
        newest_first = new_usable[np.argsort(follow_up[new_usable], kind="stable")]
        held_back = newest_first[: int(round(len(newest_first) * self.calibration_share))]
        if len(held_back) < self.min_calibration_rows:
            held_back = np.array([], dtype=int)
        fit_rows = np.setdiff1d(usable, held_back, assume_unique=True)
        self.range_rows, self.calibration_rows = int(len(fit_rows)), int(len(held_back))
        self.range_start = float(np.median(target[fit_rows]))
        for alpha in (self.low, self.high):
            self.range_models[alpha] = self._quantile_model(encoded, target, fit_rows, alpha, self.range_start)
        self.adjustment_log = 0.0
        if len(held_back):
            held = encoded.iloc[held_back]
            lo = self.range_models[self.low].predict(held, raw_score=True) + self.range_start
            hi = self.range_models[self.high].predict(held, raw_score=True) + self.range_start
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
            miss = np.maximum(lo - target[held_back], target[held_back] - hi)      # how far outside the range each held-back case fell
            self.coverage_before_adjustment = float((miss <= 1e-9).mean())
            level = min(1.0, (self.high - self.low) * (1.0 + 1.0 / len(held_back)))
            self.adjustment_log = float(np.quantile(miss, level))
        return self

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        encoded = _encode(features[self.feature_columns], self.categories)
        to_days = lambda value: np.clip(np.expm1(value), 0.0, self.cap_days)
        middle = to_days(self.middle_model.predict(encoded, raw_score=True) + self.start)
        average = np.clip(self.average_model.predict(encoded), 0.0, self.cap_days)
        lo = self.range_models[self.low].predict(encoded, raw_score=True) + self.range_start
        hi = self.range_models[self.high].predict(encoded, raw_score=True) + self.range_start
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return pd.DataFrame({"middle_days": middle, "average_days": average, "low_days": to_days(lo - self.adjustment_log),
                             "high_days": to_days(hi + self.adjustment_log), "low_days_unadjusted": to_days(lo), "high_days_unadjusted": to_days(hi)})
