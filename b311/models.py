"""Estimators of the closing curve.

Every estimator answers the same question in the same form: for a
request, the chance that the City has closed the case by the end of each
time interval (a cumulative-incidence curve over ``target.BIN_EDGES_DAYS``).
Horizon probabilities, a typical duration and a range are all read off
that curve, so they cannot contradict each other.

EmpiricalCurve
    Counting only. For each service, and for each interval, the share of
    cases that were open at the start of the interval and closed within
    it. Small services are pulled toward the all-services curve. This is
    the strong simple baseline: it is what a careful analyst would compute
    by hand.

HazardGBM
    The same per-interval question, answered by gradient-boosted trees
    that can also use the time of day, the neighborhood and the current
    state of the system. Cases still open contribute every interval they
    were watched through.

HorizonGBM
    One yes/no model per horizon, trained only on cases watched for at
    least that long. Simpler, but blind to recent cases and free to give
    answers that disagree across horizons.

DurationRegressor
    The original study's approach with corrected inputs: predict the
    duration of cases that closed. It gives a number of days, not a
    probability, and learns nothing from cases that have not closed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from b311.config import HORIZON_DAYS
from b311.features import CATEGORICAL_FEATURES
from b311.target import (
    BIN_EDGES_DAYS, CLOSED, COMPETING, STILL_OPEN, cumulative_incidence, horizon_labels, person_periods,
)

N_BINS = len(BIN_EDGES_DAYS)
OTHER = "__other__"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def bin_counts(outcomes: pd.DataFrame, groups: Optional[np.ndarray] = None, weights: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Per group and interval: cases at risk, closures and competing exits."""
    pp = person_periods(outcomes)
    key = np.zeros(len(pp), dtype=object) if groups is None else np.asarray(groups, dtype=object)[pp["row"].to_numpy()]
    w = np.ones(len(pp)) if weights is None else np.asarray(weights, dtype="float64")[pp["row"].to_numpy()]
    frame = pd.DataFrame({"group": key, "bin": pp["bin"].to_numpy(), "at_risk": w,
                          "closed": w * (pp["outcome"].to_numpy() == CLOSED),
                          "competing": w * (pp["outcome"].to_numpy() == COMPETING)})
    return frame.groupby(["group", "bin"], sort=True)[["at_risk", "closed", "competing"]].sum()


def _encode(features: pd.DataFrame, categories: Dict[str, List[str]]) -> pd.DataFrame:
    """Cast the categorical inputs to the category lists seen in training."""
    out = features.copy()
    for column, known in categories.items():
        values = out[column].astype("object")
        out[column] = pd.Categorical(values.where(values.isin(known), OTHER), categories=known + [OTHER])
    return out


def _learn_categories(features: pd.DataFrame, min_count: int = 1) -> Dict[str, List[str]]:
    categories = {}
    for column in CATEGORICAL_FEATURES:
        if column not in features.columns:
            continue
        counts = features[column].astype("object").value_counts()
        categories[column] = sorted(counts[counts >= min_count].index.astype(str).tolist())
    return categories


# ---------------------------------------------------------------------------
# Baseline: empirical curves
# ---------------------------------------------------------------------------

@dataclass
class EmpiricalCurve:
    """Closing curve by counting, per group, shrunk toward the overall curve."""

    group_column: Optional[str] = "service"
    prior_cases: float = 20.0           # strength of the pull toward the overall curve, in cases at risk
    hazards_closed: Dict[str, np.ndarray] = field(default_factory=dict)
    hazards_competing: Dict[str, np.ndarray] = field(default_factory=dict)
    overall_closed: Optional[np.ndarray] = None
    overall_competing: Optional[np.ndarray] = None
    support: Dict[str, float] = field(default_factory=dict)

    def fit(self, features: pd.DataFrame, outcomes: pd.DataFrame, weights: Optional[np.ndarray] = None) -> "EmpiricalCurve":
        overall = bin_counts(outcomes, None, weights).droplevel(0).reindex(range(N_BINS)).fillna(0.0)
        risk = overall["at_risk"].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            self.overall_closed = np.where(risk > 0, overall["closed"].to_numpy() / np.maximum(risk, 1e-12), 0.0)
            self.overall_competing = np.where(risk > 0, overall["competing"].to_numpy() / np.maximum(risk, 1e-12), 0.0)
        # Intervals nobody has been watched through yet carry no information: assume nothing more happens.
        self.hazards_closed, self.hazards_competing, self.support = {}, {}, {}
        if self.group_column is not None:
            groups = features[self.group_column].astype("object").to_numpy()
            counts = bin_counts(outcomes, groups, weights)
            for group, table in counts.groupby(level=0):
                t = table.droplevel(0).reindex(range(N_BINS)).fillna(0.0)
                n = t["at_risk"].to_numpy()
                m = self.prior_cases
                self.hazards_closed[group] = (t["closed"].to_numpy() + m * self.overall_closed) / (n + m)
                self.hazards_competing[group] = (t["competing"].to_numpy() + m * self.overall_competing) / (n + m)
                self.support[group] = float(n[0])
        return self

    def predict_hazards(self, features: pd.DataFrame) -> tuple:
        n = len(features)
        closed = np.tile(self.overall_closed, (n, 1))
        competing = np.tile(self.overall_competing, (n, 1))
        if self.group_column is not None:
            groups = features[self.group_column].astype("object").to_numpy()
            for group in pd.unique(groups):
                if group in self.hazards_closed:
                    mask = groups == group
                    closed[mask] = self.hazards_closed[group]
                    competing[mask] = self.hazards_competing[group]
        return closed, competing

    def predict_cif(self, features: pd.DataFrame) -> np.ndarray:
        closed, competing = self.predict_hazards(features)
        return cumulative_incidence(closed, competing)


# ---------------------------------------------------------------------------
# Counting with one more split
# ---------------------------------------------------------------------------

TIME_SLOTS = ("working_hours", "weekday_off_hours", "weekend_or_holiday")


def time_slot(features: pd.DataFrame) -> np.ndarray:
    """When the request arrives, in three plain groups, from the clock alone.

    working_hours        Monday to Friday, 7 am to 5 pm, not a public holiday
    weekend_or_holiday   Friday from 5 pm, Saturday, Sunday, public holidays
    weekday_off_hours    everything else
    """
    hour = features["hour"].to_numpy(); day = features["day_of_week"].to_numpy(); holiday = features["is_holiday"].to_numpy() > 0
    weekend = (day >= 5) | ((day == 4) & (hour >= 17)) | holiday
    working = (~weekend) & (day <= 4) & (hour >= 7) & (hour < 17)
    return np.where(weekend, TIME_SLOTS[2], np.where(working, TIME_SLOTS[0], TIME_SLOTS[1])).astype(object)


SPLITTERS = {
    "time_slot": time_slot,
    "neighborhood": lambda f: f["neighborhood"].astype("object").to_numpy(),
}


@dataclass
class StratifiedCurve:
    """Closing curve by counting within service and one further split.

    Three layers, each pulled toward the one above when it has few cases:
    all services -> service -> service and split (for example service and
    time slot). With ``prior_cases`` = 20, a group behaves as if 20 typical
    cases of the layer above had been added to it.
    """

    split: str = "time_slot"
    prior_cases: float = 20.0
    split_prior_cases: float = 50.0
    service_curve: Optional[EmpiricalCurve] = None
    sub_closed: Dict[tuple, np.ndarray] = field(default_factory=dict)
    sub_competing: Dict[tuple, np.ndarray] = field(default_factory=dict)

    def fit(self, features: pd.DataFrame, outcomes: pd.DataFrame, weights: Optional[np.ndarray] = None) -> "StratifiedCurve":
        self.service_curve = EmpiricalCurve(group_column="service", prior_cases=self.prior_cases).fit(features, outcomes, weights)
        service = features["service"].astype("object").to_numpy()
        sub = SPLITTERS[self.split](features)
        key = np.array([f"{a}\x1f{b}" for a, b in zip(service, sub)], dtype=object)
        counts = bin_counts(outcomes, key, weights)
        self.sub_closed, self.sub_competing = {}, {}
        m = self.split_prior_cases
        for group, table in counts.groupby(level=0):
            name, part = group.split("\x1f", 1)
            parent_closed = self.service_curve.hazards_closed.get(name, self.service_curve.overall_closed)
            parent_competing = self.service_curve.hazards_competing.get(name, self.service_curve.overall_competing)
            t = table.droplevel(0).reindex(range(N_BINS)).fillna(0.0)
            n = t["at_risk"].to_numpy()
            self.sub_closed[(name, part)] = (t["closed"].to_numpy() + m * parent_closed) / (n + m)
            self.sub_competing[(name, part)] = (t["competing"].to_numpy() + m * parent_competing) / (n + m)
        return self

    def predict_hazards(self, features: pd.DataFrame) -> tuple:
        closed, competing = self.service_curve.predict_hazards(features)
        service = features["service"].astype("object").to_numpy()
        sub = SPLITTERS[self.split](features)
        pairs = pd.Series(list(zip(service, sub)))
        for pair, index in pairs.groupby(pairs).groups.items():
            if pair in self.sub_closed:
                rows = np.asarray(index)
                closed[rows] = self.sub_closed[pair]; competing[rows] = self.sub_competing[pair]
        return closed, competing

    def predict_cif(self, features: pd.DataFrame) -> np.ndarray:
        closed, competing = self.predict_hazards(features)
        return cumulative_incidence(closed, competing)


# ---------------------------------------------------------------------------
# Time-to-event model
# ---------------------------------------------------------------------------

DEFAULT_GBM = dict(
    objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63, min_child_samples=100,
    feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_cat_to_onehot=4,
    cat_smooth=20.0, min_data_per_group=50, verbose=-1, num_threads=0,
)


@dataclass
class HazardGBM:
    """Per-interval chances of closing or leaving, from gradient-boosted trees."""

    n_rounds: int = 400
    params: Optional[dict] = None
    seed: int = 42
    feature_columns: Optional[List[str]] = None
    categories: Dict[str, List[str]] = field(default_factory=dict)
    booster: object = None
    max_bin_seen: int = N_BINS - 1

    def _design(self, features: pd.DataFrame, rows: np.ndarray, bins: np.ndarray) -> pd.DataFrame:
        design = features.iloc[rows].reset_index(drop=True)
        design["interval"] = bins.astype("float64")
        return design

    def fit(self, features: pd.DataFrame, outcomes: pd.DataFrame, weights: Optional[np.ndarray] = None) -> "HazardGBM":
        import lightgbm as lgb

        self.feature_columns = list(features.columns)
        self.categories = _learn_categories(features)
        encoded = _encode(features, self.categories)
        pp = person_periods(outcomes)
        self.max_bin_seen = int(pp["bin"].max())
        design = self._design(encoded, pp["row"].to_numpy(), pp["bin"].to_numpy())
        params = dict(DEFAULT_GBM, **(self.params or {}), seed=self.seed, bagging_seed=self.seed, feature_fraction_seed=self.seed)
        w = None if weights is None else np.asarray(weights, dtype="float64")[pp["row"].to_numpy()]
        data = lgb.Dataset(design, label=pp["outcome"].to_numpy(), weight=w, categorical_feature=list(self.categories), free_raw_data=True)
        self.booster = lgb.train(params, data, num_boost_round=self.n_rounds)
        return self

    def predict_hazards(self, features: pd.DataFrame) -> tuple:
        encoded = _encode(features[self.feature_columns], self.categories)
        n = len(encoded)
        rows = np.repeat(np.arange(n), N_BINS)
        bins = np.tile(np.arange(N_BINS), n)
        probabilities = self.booster.predict(self._design(encoded, rows, bins))
        closed = probabilities[:, CLOSED].reshape(n, N_BINS)
        competing = probabilities[:, COMPETING].reshape(n, N_BINS)
        # Beyond the longest interval anyone in training was watched through, the model has
        # seen no examples at all. Assume no further closures there instead of extrapolating.
        if self.max_bin_seen < N_BINS - 1:
            closed[:, self.max_bin_seen + 1:] = 0.0
            competing[:, self.max_bin_seen + 1:] = 0.0
        return closed, competing

    def predict_cif(self, features: pd.DataFrame) -> np.ndarray:
        closed, competing = self.predict_hazards(features)
        return cumulative_incidence(closed, competing)

    def importance(self) -> pd.Series:
        gain = self.booster.feature_importance(importance_type="gain")
        return pd.Series(gain, index=self.booster.feature_name()).sort_values(ascending=False)


PRIOR_CLOSED = [f"prior_closed_{j}" for j in range(N_BINS)]
PRIOR_COMPETING = [f"prior_competing_{j}" for j in range(N_BINS)]

CAREFUL_GBM = dict(learning_rate=0.03, num_leaves=15, min_child_samples=200, lambda_l2=10.0, feature_fraction=0.8,
                   bagging_fraction=0.8, bagging_freq=1)


@dataclass
class BoostedFromBaseline:
    """Trees that start from the counting baseline and learn only corrections.

    For every case and interval, the counting model (refreshed at the
    case's own information cutoff) already gives three chances: stays
    open, closes, leaves by a competing event. Boosting starts from the
    logarithms of those chances instead of from a blank slate. With no
    useful pattern left to find, the trees add nothing and the forecast
    equals the baseline. Small trees and strong shrinkage keep the
    corrections modest.

    The baseline's per-interval chances must be supplied as columns
    ``prior_closed_j`` and ``prior_competing_j`` of the feature table.
    """

    n_rounds: int = 200
    params: Optional[dict] = None
    seed: int = 42
    use_columns: Optional[List[str]] = None
    feature_columns: Optional[List[str]] = None
    categories: Dict[str, List[str]] = field(default_factory=dict)
    booster: object = None

    @staticmethod
    def _init(prior_closed: np.ndarray, prior_competing: np.ndarray) -> np.ndarray:
        closed = np.clip(prior_closed, 1e-5, 1 - 2e-5); competing = np.clip(prior_competing, 1e-5, 1 - 2e-5)
        stay = np.clip(1.0 - closed - competing, 1e-5, None)
        total = stay + closed + competing
        return np.log(np.column_stack([stay / total, closed / total, competing / total]))

    def _design(self, encoded: pd.DataFrame, features: pd.DataFrame, rows: np.ndarray, bins: np.ndarray):
        design = encoded.iloc[rows].reset_index(drop=True)
        design["interval"] = bins.astype("float64")
        prior_closed = features[PRIOR_CLOSED].to_numpy()[rows, bins]
        prior_competing = features[PRIOR_COMPETING].to_numpy()[rows, bins]
        design["baseline_chance_of_closing"] = prior_closed
        return design, self._init(prior_closed, prior_competing)

    def fit(self, features: pd.DataFrame, outcomes: pd.DataFrame, weights: Optional[np.ndarray] = None) -> "BoostedFromBaseline":
        import lightgbm as lgb

        columns = self.use_columns or [c for c in features.columns if c not in PRIOR_CLOSED + PRIOR_COMPETING and c != "service"]
        self.feature_columns = list(columns)
        self.categories = _learn_categories(features[columns])
        encoded = _encode(features[columns], self.categories)
        pp = person_periods(outcomes)
        design, init = self._design(encoded, features, pp["row"].to_numpy(), pp["bin"].to_numpy())
        params = dict(DEFAULT_GBM, **CAREFUL_GBM, **(self.params or {}), seed=self.seed, bagging_seed=self.seed, feature_fraction_seed=self.seed)
        data = lgb.Dataset(design, label=pp["outcome"].to_numpy(), init_score=init.reshape(-1, order="F"),
                           categorical_feature=list(self.categories), free_raw_data=True)
        self.booster = lgb.train(params, data, num_boost_round=self.n_rounds)
        return self

    def predict_hazards(self, features: pd.DataFrame) -> tuple:
        encoded = _encode(features[self.feature_columns], self.categories)
        n = len(encoded)
        rows = np.repeat(np.arange(n), N_BINS); bins = np.tile(np.arange(N_BINS), n)
        design, init = self._design(encoded, features, rows, bins)
        raw = self.booster.predict(design, raw_score=True) + init
        raw -= raw.max(axis=1, keepdims=True)
        probabilities = np.exp(raw); probabilities /= probabilities.sum(axis=1, keepdims=True)
        return probabilities[:, CLOSED].reshape(n, N_BINS), probabilities[:, COMPETING].reshape(n, N_BINS)

    def predict_cif(self, features: pd.DataFrame) -> np.ndarray:
        closed, competing = self.predict_hazards(features)
        return cumulative_incidence(closed, competing)

    def importance(self) -> pd.Series:
        return pd.Series(self.booster.feature_importance(importance_type="gain"), index=self.booster.feature_name()).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Fixed-horizon models
# ---------------------------------------------------------------------------

@dataclass
class HorizonGBM:
    """One yes/no model per horizon, each trained on cases watched long enough."""

    horizons: Sequence[float] = HORIZON_DAYS
    n_rounds: int = 300
    params: Optional[dict] = None
    seed: int = 42
    feature_columns: Optional[List[str]] = None
    categories: Dict[str, List[str]] = field(default_factory=dict)
    boosters: Dict[int, object] = field(default_factory=dict)
    base_rates: Dict[int, float] = field(default_factory=dict)
    trained_rows: Dict[int, int] = field(default_factory=dict)

    def fit(self, features: pd.DataFrame, outcomes: pd.DataFrame, weights: Optional[np.ndarray] = None) -> "HorizonGBM":
        import lightgbm as lgb

        self.feature_columns = list(features.columns)
        self.categories = _learn_categories(features)
        encoded = _encode(features, self.categories)
        labels = horizon_labels(outcomes, self.horizons)
        params = dict(DEFAULT_GBM, **(self.params or {}), seed=self.seed, bagging_seed=self.seed, feature_fraction_seed=self.seed)
        params.update(objective="binary"); params.pop("num_class", None)
        for h in self.horizons:
            y = labels[f"closed_within_{int(h)}d"].to_numpy()
            known = ~np.isnan(y)
            self.trained_rows[int(h)] = int(known.sum())
            self.base_rates[int(h)] = float(y[known].mean()) if known.any() else np.nan
            if known.sum() < 200 or len(np.unique(y[known])) < 2:
                continue  # too little matured history for this horizon: fall back to the base rate
            w = None if weights is None else np.asarray(weights, dtype="float64")[known]
            data = lgb.Dataset(encoded[known], label=y[known], weight=w, categorical_feature=list(self.categories))
            self.boosters[int(h)] = lgb.train(params, data, num_boost_round=self.n_rounds)
        return self

    def predict_horizons(self, features: pd.DataFrame) -> pd.DataFrame:
        encoded = _encode(features[self.feature_columns], self.categories)
        out = {}
        for h in self.horizons:
            booster = self.boosters.get(int(h))
            out[f"closed_within_{int(h)}d"] = booster.predict(encoded) if booster is not None else np.full(len(encoded), self.base_rates.get(int(h), np.nan))
        return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# The original study's approach, with corrected inputs
# ---------------------------------------------------------------------------

@dataclass
class DurationRegressor:
    """Predict days to closure from cases that closed (CatBoost, absolute-error loss on log days)."""

    iterations: int = 600
    seed: int = 42
    feature_columns: Optional[List[str]] = None
    cat_columns: List[str] = field(default_factory=list)
    model: object = None
    trained_rows: int = 0

    def fit(self, features: pd.DataFrame, outcomes: pd.DataFrame, weights: Optional[np.ndarray] = None) -> "DurationRegressor":
        from catboost import CatBoostRegressor, Pool

        self.feature_columns = list(features.columns)
        closed = (outcomes["state"].to_numpy() == CLOSED)
        self.trained_rows = int(closed.sum())
        frame = features[closed].copy()
        self.cat_columns = [c for c in CATEGORICAL_FEATURES if c in frame.columns]
        for column in self.cat_columns:
            frame[column] = frame[column].astype(str)
        target = np.log1p(outcomes["time_days"].to_numpy()[closed])
        w = None if weights is None else np.asarray(weights)[closed]
        self.model = CatBoostRegressor(iterations=self.iterations, depth=8, learning_rate=0.05, l2_leaf_reg=3.0,
                                       loss_function="MAE", random_seed=self.seed, verbose=0, thread_count=-1)
        self.model.fit(Pool(frame, target, cat_features=self.cat_columns, weight=w))
        return self

    def predict_days(self, features: pd.DataFrame) -> np.ndarray:
        frame = features[self.feature_columns].copy()
        for column in self.cat_columns:
            frame[column] = frame[column].astype(str)
        return np.clip(np.expm1(self.model.predict(frame)), 0.0, None)


# ---------------------------------------------------------------------------
# Wrappers used by experiments
# ---------------------------------------------------------------------------

@dataclass
class ColumnSubset:
    """Run a model on some of the feature columns (for measuring what a feature group adds)."""

    inner: object
    columns: List[str]

    def fit(self, features: pd.DataFrame, outcomes: pd.DataFrame, weights: Optional[np.ndarray] = None):
        self.inner.fit(features[self.columns], outcomes, weights) if weights is not None else self.inner.fit(features[self.columns], outcomes)
        return self

    def predict_cif(self, features: pd.DataFrame) -> np.ndarray:
        return self.inner.predict_cif(features[self.columns])


class HorizonCalibrator:
    """Monotone correction of forecasts, one per horizon (isotonic regression).

    Isotonic regression finds the non-decreasing step function that maps
    stated probabilities to observed frequencies with the least squared
    error. It can fix a model that is systematically too high or too low
    in some range without changing the order of its forecasts.
    """

    def __init__(self, horizons: Sequence[float] = HORIZON_DAYS, min_cases: int = 500):
        self.horizons = horizons; self.min_cases = min_cases; self.maps: Dict[int, object] = {}

    def fit(self, pred: pd.DataFrame, labels: pd.DataFrame) -> "HorizonCalibrator":
        from sklearn.isotonic import IsotonicRegression
        for h in self.horizons:
            name = f"closed_within_{int(h)}d"
            y = labels[name].to_numpy(); p = pred[name].to_numpy()
            known = ~np.isnan(y) & ~np.isnan(p)
            if known.sum() >= self.min_cases and len(np.unique(y[known])) == 2:
                self.maps[int(h)] = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p[known], y[known])
        return self

    def transform(self, pred: pd.DataFrame) -> pd.DataFrame:
        out = pred.copy()
        columns = []
        for h in self.horizons:
            name = f"closed_within_{int(h)}d"
            if int(h) in self.maps:
                out[name] = self.maps[int(h)].predict(pred[name].to_numpy())
            columns.append(name)
        # A later horizon can never be less likely than an earlier one.
        out[columns] = np.maximum.accumulate(out[columns].to_numpy(), axis=1)
        return out
