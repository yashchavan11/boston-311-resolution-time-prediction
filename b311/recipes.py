"""Model recipes: one place that says how a model is fitted, stored and used.

The experiments, the final evaluation, the bundle builder, the web service
and the monitoring jobs all go through this module, so a forecast shown to
a resident is produced by the same code that was evaluated.

A recipe has up to two parts.

Counting part
    Closing curves by counting. It needs no training beyond the counts
    themselves and is recomputed from every new snapshot of the City's
    data. Kinds: ``service`` (one curve per service), ``time_slot``
    (service and time slot) and ``slot_translated`` (the same, with each
    service starting from its translated legacy curve).

Tree part
    Boosted trees fitted on new-system and mapped legacy rows, with an
    input saying which system a row came from. It is fitted by the
    training job and changes only when a new model is promoted.

With both parts the forecast is the plain average of the two closing
curves.

Storage uses text only (JSON, and LightGBM's text model format), so that
loading a model never executes anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from b311.models import (
    N_BINS, EmpiricalCurve, HazardGBM, PriorCurve, StratifiedCurve, bin_counts, translate_curves,
)
from b311.target import cumulative_incidence

LEGACY_FLAG = "from_legacy_system"
SEPARATOR = "\x1f"


@dataclass(frozen=True)
class Recipe:
    name: str
    counting: Optional[str]          # "overall", "service", "time_slot", "slot_translated" or None
    trees: Optional[str]             # "joint_flag" or None
    description: str

    @property
    def needs_legacy(self) -> bool:
        return self.trees == "joint_flag" or self.counting == "slot_translated"


RECIPES: Dict[str, Recipe] = {r.name: r for r in (
    Recipe("overall_curve", "overall", None, "One closing curve for every request, whatever the issue. The no-skill baseline that any real model has to beat."),
    Recipe("service_curve_daily", "service", None, "One closing curve per service, by counting, recomputed from every publication of the City's data."),
    Recipe("curve_daily_time_slot", "time_slot", None, "Closing curves by service and time of filing (working hours, weekday off-hours, weekend or holiday)."),
    Recipe("curve_daily_slot_translated", "slot_translated", None,
           "Closing curves by service and time of filing. A service with little history starts from its legacy record, shifted by the average change between the two systems."),
    Recipe("gbm_joint_flag", None, "joint_flag", "Boosted trees fitted on new-system and mapped legacy cases, with an input for the source system."),
    Recipe("blend_slot_curve_joint_gbm", "time_slot", "joint_flag", "The average of the time-slot closing curve and the boosted trees."),
)}


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def fit_counting(kind: str, features: pd.DataFrame, outcomes: pd.DataFrame, legacy_curve: Optional[EmpiricalCurve] = None):
    """Fit the counting part on new-system rows. ``legacy_curve`` is needed for ``slot_translated`` only."""
    if kind == "overall":
        curve = EmpiricalCurve(group_column=None).fit(features, outcomes)
        curve.group_column = "service"                 # no per-service curve exists, so every service falls back to the overall one
        return curve
    if kind == "service":
        return EmpiricalCurve(group_column="service").fit(features, outcomes)
    if kind == "time_slot":
        return StratifiedCurve(split="time_slot").fit(features, outcomes)
    if kind == "slot_translated":
        if legacy_curve is None:
            raise ValueError("the translated prior needs the legacy curves")
        closed, competing, _ = translate_curves(bin_counts(outcomes, features["service"].astype("object").to_numpy()),
                                                legacy_curve.hazards_closed, legacy_curve.hazards_competing)
        return StratifiedCurve(split="time_slot", base=PriorCurve(closed, competing)).fit(features, outcomes)
    raise ValueError(f"unknown counting kind {kind!r}")


def fit_trees(kind: str, features: pd.DataFrame, outcomes: pd.DataFrame, legacy_features: pd.DataFrame, legacy_outcomes: pd.DataFrame,
              n_rounds: int = 400, seed: int = 42) -> HazardGBM:
    """Fit the tree part on new-system rows plus mapped legacy rows."""
    if kind != "joint_flag":
        raise ValueError(f"unknown tree kind {kind!r}")
    columns = list(features.columns)
    both_x = pd.concat([features.assign(**{LEGACY_FLAG: 0.0}), legacy_features[columns + [LEGACY_FLAG]]], ignore_index=True)
    both_y = pd.concat([outcomes, legacy_outcomes], ignore_index=True)
    # Make the histogram layout explicit for this local edition. Otherwise
    # LightGBM benchmarks two paths on startup and can choose differently
    # across machines. This changes no already-fitted release.
    settings = {"num_threads": 1, "deterministic": True, "force_col_wise": True}
    return HazardGBM(n_rounds=n_rounds, seed=seed, params=settings).fit(both_x, both_y)


# ---------------------------------------------------------------------------
# A fitted model, ready to forecast
# ---------------------------------------------------------------------------

@dataclass
class FittedModel:
    recipe: Recipe
    counting: Any = None
    trees: Optional[HazardGBM] = None

    def predict_cif(self, features: pd.DataFrame) -> np.ndarray:
        """Closing curve for each request: chance of closure by the end of each interval."""
        parts = []
        if self.counting is not None:
            parts.append(self.counting.predict_cif(features))
        if self.trees is not None:
            flagged = features.assign(**{LEGACY_FLAG: 0.0}) if LEGACY_FLAG in self.trees.feature_columns else features
            parts.append(self.trees.predict_cif(flagged))
        if not parts:
            raise ValueError("the model has no part to forecast with")
        return np.mean(parts, axis=0)

    # -- storage -----------------------------------------------------------------
    def counting_payload(self) -> Optional[Dict[str, Any]]:
        if self.counting is None:
            return None
        model = self.counting
        service = model.service_curve if isinstance(model, StratifiedCurve) else model
        payload: Dict[str, Any] = {
            "kind": self.recipe.counting,
            "overall": {"closed": _floats(service.overall_closed), "competing": _floats(service.overall_competing)},
            "services": {str(k): {"closed": _floats(service.hazards_closed[k]), "competing": _floats(service.hazards_competing[k])} for k in sorted(service.hazards_closed)},
        }
        if isinstance(model, StratifiedCurve):
            payload["split"] = model.split
            payload["slots"] = {f"{name}{SEPARATOR}{part}": {"closed": _floats(model.sub_closed[(name, part)]), "competing": _floats(model.sub_competing[(name, part)])}
                                for name, part in sorted(model.sub_closed)}
        return payload

    def trees_payload(self) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        if self.trees is None:
            return None, None
        return self.trees.booster.model_to_string(), {"feature_columns": list(self.trees.feature_columns), "categories": self.trees.categories,
                                                      "max_bin_seen": int(self.trees.max_bin_seen), "n_rounds": int(self.trees.n_rounds)}


def _floats(values) -> List[float]:
    return [float(v) for v in values]


def _arrays(entry: Dict[str, List[float]]) -> Tuple[np.ndarray, np.ndarray]:
    closed, competing = np.asarray(entry["closed"], dtype="float64"), np.asarray(entry["competing"], dtype="float64")
    if closed.shape != (N_BINS,) or competing.shape != (N_BINS,):
        raise ValueError("a stored curve has the wrong number of intervals")
    if not (np.isfinite(closed).all() and np.isfinite(competing).all() and (closed >= 0).all() and (competing >= 0).all() and (closed + competing <= 1 + 1e-9).all()):
        raise ValueError("a stored curve holds values that are not probabilities")
    return closed, competing


def load_model(recipe_name: str, counting_payload: Optional[Dict[str, Any]], trees_text: Optional[str], trees_meta: Optional[Dict[str, Any]]) -> FittedModel:
    """Rebuild a fitted model from what a bundle stores. Raises ValueError on anything malformed."""
    if recipe_name not in RECIPES:
        raise ValueError(f"unknown recipe {recipe_name!r}")
    recipe = RECIPES[recipe_name]
    counting = None
    if recipe.counting is not None:
        if not counting_payload:
            raise ValueError("the recipe needs closing curves and the bundle has none")
        service = EmpiricalCurve(group_column="service")
        service.overall_closed, service.overall_competing = _arrays(counting_payload["overall"])
        for name, entry in counting_payload["services"].items():
            service.hazards_closed[name], service.hazards_competing[name] = _arrays(entry)
        counting = service
        if recipe.counting in ("time_slot", "slot_translated"):
            stratified = StratifiedCurve(split=counting_payload.get("split", "time_slot"))
            stratified.service_curve = service
            for key, entry in counting_payload.get("slots", {}).items():
                name, part = key.split(SEPARATOR, 1)
                stratified.sub_closed[(name, part)], stratified.sub_competing[(name, part)] = _arrays(entry)
            counting = stratified
    trees = None
    if recipe.trees is not None:
        if not trees_text or not trees_meta:
            raise ValueError("the recipe needs a tree model and the bundle has none")
        import lightgbm as lgb
        trees = HazardGBM(n_rounds=int(trees_meta.get("n_rounds", 0)))
        trees.booster = lgb.Booster(model_str=trees_text)
        trees.feature_columns = list(trees_meta["feature_columns"]); trees.categories = {k: list(v) for k, v in trees_meta["categories"].items()}
        trees.max_bin_seen = int(trees_meta["max_bin_seen"])
        expected = trees.feature_columns + ["interval"]
        if list(trees.booster.feature_name()) != expected:
            raise ValueError("the tree model's inputs do not match the input list stored with it")
    return FittedModel(recipe, counting, trees)


def check_curves(cif: np.ndarray) -> None:
    """A closing curve must be a probability that never decreases over time."""
    if not np.isfinite(cif).all() or (cif < -1e-9).any() or (cif > 1 + 1e-9).any() or (np.diff(cif, axis=1) < -1e-9).any():
        raise ValueError("a forecast curve is not a valid non-decreasing probability")
