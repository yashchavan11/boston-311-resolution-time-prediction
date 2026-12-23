"""The protocol's recipes, each as a closing curve per request, computed the same way for any window.

Every recipe below is named in section 3 of docs/product/request_signals_protocol.md. Nothing here decides
anything: the code that counts and the code that fits trees are the product's (``b311``) and this research's
(``counting.py``, ``pace.py``, ``place.py``) as they stood when the protocol was committed. This module only
puts them in one place, so that the rehearsal on development requests and the one run on new requests go
through the same lines.

How a window is replayed
------------------------
One table holds every new-system case as the City's file shows it at the end. A counting curve is recounted for
each morning from what had been published by then: the replay reads opening and closing times and ignores
everything later. Trees are fitted once, on cases opened before a cutoff with their outcomes as known at that
cutoff, and are then held. A forecast for a request uses the inputs of its own information cutoff. The rows the
trees are fitted on are put together in ``run.py``, by the product's own training functions.

Recipes
-------
reference            one closing curve per service
simple_primary       the service curve on two scales (all history, and the last weeks pulled toward it)
simple_8h            the curve by service, kind of day, part of the day and neighborhood
place                simple_primary split by street, open space or no point. For 8 hours: simple_8h with the split first
place_in_blend       the released design with its counting half split by place, then time slot. The trees are the released ones
released_blend       the average of the time-slot curve and the released trees (fitted at the end of development)
released_refit       the same recipe with trees fitted at the start of the window
operational_blend    the refitted recipe with ten more inputs for the trees: in an open space, filed in the app, and
                     eight numbers on the service's recent pace as the City's file shows them
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from b311.experiments import Prepared
from b311.features import daily_cutoffs
from b311.models import HazardGBM
from b311.recipes import LEGACY_FLAG
from benchmarks.request_signals import pace
from benchmarks.request_signals.counting import Level, Replay

PLACE_INPUTS = ["in_open_space", "filed_in_app"]
PACE_INPUTS = ["city_pace_4h", "city_pace_8h", "city_pace_1d", "city_arrivals_ratio", "city_cleared_ratio", "city_open_recent", "city_arrivals_24h", "city_closures_24h"]
OPERATIONAL_INPUTS = PLACE_INPUTS + PACE_INPUTS            # tree_challenger.VARIANTS["all_city_file"], in the same order
APP_CHANNEL = "BOS311"                                      # how the City's file names requests filed in its app
ROUNDS, SEED = 400, 42                                      # the release settings
COUNTING = ("reference", "simple_primary", "simple_8h", "time_slot", "place_primary", "place_8h", "place_time_slot")
SCORED = ("reference", "simple_primary", "simple_8h", "place", "place_in_blend", "released_blend", "released_refit", "operational_blend")


def place_code(has_point: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """0 on a street or sidewalk, 1 inside an open space, 2 where the request has no point. A missing point is its own group, never a guess."""
    has_point = np.asarray(has_point, dtype=bool); inside = np.asarray(inside, dtype=bool)
    return np.where(~has_point, 2, np.where(inside, 1, 0)).astype("int64")


def extra_inputs(prep: Prepared, has_point: np.ndarray, inside: np.ndarray) -> pd.DataFrame:
    """The ten operational inputs for every case of the table, each from what was known when the case was filed."""
    everyone = np.arange(len(prep.cases))
    out = pd.DataFrame({"in_open_space": np.where(np.asarray(has_point, dtype=bool), np.asarray(inside, dtype=float), np.nan),
                        "filed_in_app": (prep.cases["channel_raw"].astype(str) == APP_CHANNEL).to_numpy(dtype=float)})
    city = pace.pace_features(prep, everyone, pace.known_at_city_file(prep, everyone))
    for name in PACE_INPUTS:
        out[name] = city[name[len("city_"):]].to_numpy()
    return out[OPERATIONAL_INPUTS]


def fit_frames(both_x: pd.DataFrame, both_y: pd.DataFrame, rounds: int = ROUNDS, seed: int = SEED, threads: Optional[int] = None) -> HazardGBM:
    """The release's tree model on the given rows. ``threads`` changes how fast it is fitted, and nothing about the recipe."""
    return HazardGBM(n_rounds=rounds, seed=seed, params=None if threads is None else {"num_threads": int(threads)}).fit(both_x, both_y)


def trees_to_text(model: HazardGBM) -> Dict[str, object]:
    """A fitted tree model as text and a few facts, the way the product stores one. Loading it executes nothing."""
    return {"text": model.booster.model_to_string(), "meta": {"feature_columns": list(model.feature_columns), "categories": model.categories,
                                                               "max_bin_seen": int(model.max_bin_seen), "n_rounds": int(model.n_rounds)}}


def trees_from_text(text: str, meta: Dict[str, object]) -> HazardGBM:
    import lightgbm as lgb
    model = HazardGBM(n_rounds=int(meta.get("n_rounds", 0)))
    model.booster = lgb.Booster(model_str=text)
    model.feature_columns = list(meta["feature_columns"]); model.categories = {k: list(v) for k, v in meta["categories"].items()}
    model.max_bin_seen = int(meta["max_bin_seen"])
    if list(model.booster.feature_name()) != model.feature_columns + ["interval"]:
        raise ValueError("the tree model's inputs do not match the input list stored with it")
    return model


def tree_curves(model: HazardGBM, prep: Prepared, rows: np.ndarray, extra: Optional[pd.DataFrame] = None, features: Optional[pd.DataFrame] = None) -> np.ndarray:
    """The trees' closing curve for the requests at ``rows``. ``features`` replaces the table's own inputs for those requests, row for row:
    it is how a request filed on a day without a publication gets the inputs of the last file there was."""
    features = (prep.features.iloc[rows] if features is None else features).reset_index(drop=True)
    if extra is not None:
        features = pd.concat([features, extra.iloc[rows].reset_index(drop=True)], axis=1)
    return model.predict_cif(features.assign(**{LEGACY_FLAG: 0.0}))


def counting_curves(prep: Prepared, rows: np.ndarray, where: np.ndarray, mornings: Optional[pd.DatetimeIndex] = None, log: Callable[[str], None] = lambda m: None,
                    counted_at: Optional[pd.Series] = None) -> Dict[str, np.ndarray]:
    """Every counting curve the protocol names, for the requests at ``rows``, recounted for each request's own morning.

    ``counted_at`` gives, for each request, a moment whose morning the curve is counted from. It defaults to the moment of filing.
    After a day without a publication it is a moment of the last day that had one, so that the curve is the one in service that day."""
    rows = np.asarray(rows)
    moments = prep.cases["opened_at"].iloc[rows] if counted_at is None else pd.Series(pd.to_datetime(counted_at))
    if mornings is None:
        mornings = daily_cutoffs(moments.min() - pd.Timedelta(days=2), moments.max() + pd.Timedelta(days=1))
    replay = Replay(prep, rows, mornings, forecast_at=None if counted_at is None else moments)
    kind, part, slot = replay.day_kind_level(), replay.part_of_day_level(), replay.slot_level()
    hood = replay.column_level("neighborhood", prep.cases["neighborhood"])
    place = Level("place", np.asarray(where, dtype="int64"), 3)
    recent = dict(recent_half_life=28.0, recent_strength=200.0)
    # The two fine splits are replayed four mornings at a time instead of sixteen. That changes how much memory a pass
    # holds and nothing else: the counting test "replaying a few mornings at a time gives the same curves" holds it so.
    few = dict(mornings_per_pass=4)
    recipes = {"reference": lambda: replay.nested([]), "simple_primary": lambda: replay.nested([], **recent), "simple_8h": lambda: replay.nested([kind, part, hood], **few),
               "time_slot": lambda: replay.nested([slot]), "place_primary": lambda: replay.nested([place], **recent),
               "place_8h": lambda: replay.nested([place, kind, part, hood], **few), "place_time_slot": lambda: replay.nested([place, slot])}
    out = {}
    for name in COUNTING:
        started = time.time()
        out[name] = recipes[name]()
        log(f"  counting: {name:16s} {time.time() - started:5.1f} s")
    return out


@dataclass
class Forecasts:
    """One closing curve per request and recipe. ``short`` holds the curve a recipe uses for horizons under a day, where that differs."""

    long: Dict[str, np.ndarray] = field(default_factory=dict)
    short: Dict[str, np.ndarray] = field(default_factory=dict)
    seconds: Dict[str, float] = field(default_factory=dict)

    def curve(self, name: str, horizon_days: Optional[float]) -> np.ndarray:
        if horizon_days is not None and horizon_days < 1 and name in self.short:
            return self.short[name]
        return self.long[name]


def assemble(counting: Dict[str, np.ndarray], released_trees: np.ndarray, refit_trees: np.ndarray, operational_trees: np.ndarray) -> Forecasts:
    """Put the pieces together as the protocol defines each recipe."""
    out = Forecasts()
    out.long["reference"] = counting["reference"]
    out.long["simple_primary"] = counting["simple_primary"]
    out.long["simple_8h"] = counting["simple_8h"]
    out.long["place"] = counting["place_primary"]; out.short["place"] = counting["place_8h"]
    out.long["released_blend"] = (counting["time_slot"] + released_trees) / 2.0
    out.long["place_in_blend"] = (counting["place_time_slot"] + released_trees) / 2.0
    out.long["released_refit"] = (counting["time_slot"] + refit_trees) / 2.0
    out.long["operational_blend"] = (counting["time_slot"] + operational_trees) / 2.0
    return out


def same_as(a: np.ndarray, b: np.ndarray, tolerance: float = 1e-6) -> bool:
    """Two sets of curves agree at every point of every request."""
    return a.shape == b.shape and bool(np.nanmax(np.abs(a - b)) < tolerance)
