"""Fit a recipe on everything known at a given moment.

Used by the final evaluation (as of the start of the reserved period), by
the training job that produces a challenger, and by the bundle builder.
The moment is explicit, and nothing recorded after it is read: the case
table is cut with ``as_of`` first, and every label is "what was known
then".
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from b311.asof import as_of
from b311.features import build_features, build_state, calendar_features, daily_cutoffs
from b311.models import EmpiricalCurve
from b311.pooled import legacy_training_rows, prepare_legacy
from b311.recipes import RECIPES, FittedModel, Recipe, fit_counting, fit_trees
from b311.schema import NEW_SYSTEM
from b311.target import outcome_frame


@dataclass
class TrainingData:
    view: pd.DataFrame            # new-system cases as visible at the cutoff
    features: pd.DataFrame        # their model inputs, each computed from what was published before the case arrived
    outcomes: pd.DataFrame        # their outcomes as known at the cutoff


def counting_inputs(view: pd.DataFrame) -> pd.DataFrame:
    """The inputs the counting part reads: the service and the clock. No system state is needed."""
    opened = pd.to_datetime(view["opened_at"]).reset_index(drop=True)
    frame = calendar_features(opened)
    frame.insert(0, "neighborhood", view["neighborhood"].astype("object").where(view["neighborhood"].notna(), "unknown").to_numpy())
    frame.insert(0, "service", view["service_raw"].astype("object").where(view["service_raw"].notna(), "unknown").to_numpy())
    return frame


def new_system_training_data(cases: pd.DataFrame, cutoff: pd.Timestamp) -> TrainingData:
    view = as_of(cases[cases["source_system"] == NEW_SYSTEM], cutoff).reset_index(drop=True)
    state = build_state(view, daily_cutoffs(view["opened_at"].min(), cutoff), valid_until=cutoff)
    requests = pd.DataFrame({"service": view["service_raw"].astype("object"), "neighborhood": view["neighborhood"].astype("object"), "opened_at": view["opened_at"]})
    return TrainingData(view, build_features(requests, state), outcome_frame(view, cutoff).reset_index(drop=True))


def legacy_curve_at(cases: pd.DataFrame, new_view: pd.DataFrame, cutoff: pd.Timestamp) -> Tuple[EmpiricalCurve, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Legacy closing curves per mapped service, with the rows they were counted from."""
    history = prepare_legacy(cases, new_view, cutoff)
    features, outcomes = legacy_training_rows(history, cutoff)
    return EmpiricalCurve(group_column="service").fit(features, outcomes), features, outcomes, {"legacy_cases": int(len(features)), "left_out": history.excluded}


def fit_recipe(recipe_name: str, cases: pd.DataFrame, cutoff: pd.Timestamp, seed: int = 42, n_rounds: int = 400) -> Tuple[FittedModel, Dict[str, Any]]:
    """Fit every part of a recipe on what was known at ``cutoff``."""
    recipe: Recipe = RECIPES[recipe_name]
    started = time.time()
    info: Dict[str, Any] = {"recipe": recipe_name, "trained_as_of": str(cutoff), "seed": seed}
    legacy_curve = legacy_x = legacy_y = None
    if recipe.trees is not None:
        data = new_system_training_data(cases, cutoff)
    else:
        view = as_of(cases[cases["source_system"] == NEW_SYSTEM], cutoff).reset_index(drop=True)
        data = TrainingData(view, counting_inputs(view), outcome_frame(view, cutoff).reset_index(drop=True))
    info["new_system_cases"] = int(len(data.view))
    if recipe.needs_legacy:
        legacy_curve, legacy_x, legacy_y, legacy_info = legacy_curve_at(cases, data.view, cutoff)
        info.update(legacy_info)
    counting = fit_counting(recipe.counting, data.features, data.outcomes, legacy_curve) if recipe.counting else None
    trees = fit_trees(recipe.trees, data.features, data.outcomes, legacy_x, legacy_y, n_rounds=n_rounds, seed=seed) if recipe.trees else None
    info["fit_seconds"] = round(time.time() - started, 1)
    model = FittedModel(recipe, counting, trees)
    model.legacy_curve = legacy_curve if recipe.counting == "slot_translated" else None
    return model, info
