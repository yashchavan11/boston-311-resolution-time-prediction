"""Turn a resident's question into an answer, from a loaded bundle.

No City download happens here. Everything comes from the bundle: the
model, the state of the system at the last data cutoff, and the evidence
shown beside an estimate. Inputs are built by the same function that
built the training data (``b311.features.build_features``) and the curve
comes from the same model code that was evaluated (``b311.recipes``).

``forecast`` supplies model curves for batches. The resident interface
uses five-minute steps and a separate wording and abstention policy.
The operational model log does not establish what a visitor was shown.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from b311.bundle import REQUIRED_FILES, Bundle, BundleError, invented_metadata
from b311.clock import BOSTON_TZ
from b311.config import HORIZON_DAYS
from b311.evaluate import quantile_days
from b311.features import build_features
from b311.recipes import RECIPES, check_curves, load_model
from b311.target import BIN_EDGES_DAYS, median_days

EDGES = [float(e) for e in BIN_EDGES_DAYS]
STALE_AFTER_HOURS = 48.0          # the City exports daily; beyond this the answer carries a warning
EXPIRED_AFTER_HOURS = 96.0        # beyond this no forecast is shown
OFFICIAL_311_URL = "https://www.boston.gov/departments/boston-311"
TIME_STEP_MINUTES = 5             # a request is answered for the start of its five-minute step
TABLES_KEPT = 6

SUPPORTED, LIMITED, UNSUPPORTED = "supported", "limited", "unsupported"
UNAVAILABLE = "unavailable"


class UnknownOption(ValueError):
    """The request names a service or neighborhood that is not in the options list."""

    def __init__(self, field: str, value: str):
        super().__init__(f"unknown {field}")
        self.field = field
        self.value = value


def boston_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz=BOSTON_TZ).tz_localize(None)


@dataclass
class Predictor:
    bundle: Bundle

    def __post_init__(self) -> None:
        self.services: Dict[str, Dict[str, Any]] = {s["name"]: s for s in self.bundle.options["services"]}
        self.neighborhoods: List[str] = list(self.bundle.options["neighborhoods"])
        try:
            self.model = load_model(self.bundle.recipe, self.bundle.curves, self.bundle.trees_text, self.bundle.manifest.get("trees"))
        except (ValueError, KeyError, TypeError) as exc:
            raise BundleError(f"the model in the bundle cannot be used: {exc}") from exc
        self.description = RECIPES[self.bundle.recipe].description
        self._tables: "OrderedDict[pd.Timestamp, pd.DataFrame]" = OrderedDict()
        self._lock = threading.Lock()               # held for a moment, to look a table up or to put one away
        self._computing = threading.Lock()          # held while a table is computed: one at a time

    # -- tables -------------------------------------------------------------------
    def forecast(self, requests: pd.DataFrame, with_curves: bool = False, ignore_support: bool = False) -> pd.DataFrame:
        """Forecasts for a table with ``service``, ``neighborhood`` and ``opened_at`` (Boston local time).

        One row per request: its status today, the chance of closure by each
        horizon the service supports (missing otherwise), a typical duration
        and a range where they exist, and the age of the data used. With
        ``with_curves`` the full closing curve of each answered request is
        added (column ``cif``), which the evaluation needs to check ranges.

        ``ignore_support`` is for evaluation only: the model is asked about
        every request, including those the product would decline, so that
        "all requests" can be reported next to "answered requests". The
        ``status`` column still says what the product would have done.
        """
        requests = requests.reset_index(drop=True)
        features = build_features(requests[["service", "neighborhood", "opened_at"]], self.bundle.state, live=True)
        age = features["state_age_hours"].to_numpy(dtype="float64")
        status = requests["service"].map(lambda s: self.services.get(s, {}).get("status", UNSUPPORTED)).to_numpy(dtype=object)
        status = np.where(age > EXPIRED_AFTER_HOURS, UNAVAILABLE, status)
        out = pd.DataFrame({"status": status, "data_age_hours": age})
        for h in HORIZON_DAYS:
            out[f"closed_within_{int(h)}d"] = np.nan
        out["typical_days"] = np.nan; out["range_low_days"] = np.nan; out["range_high_days"] = np.nan; out["longest_horizon_days"] = np.nan
        if with_curves:
            out["cif"] = None
        answer = np.arange(len(out)) if ignore_support else np.flatnonzero(status == SUPPORTED)
        if len(answer) == 0:
            return out
        cif = self.model.predict_cif(features.iloc[answer].reset_index(drop=True))
        check_curves(cif)
        if with_curves:
            curves = np.empty(len(out), dtype=object)
            for position, row in zip(answer, cif.astype("float32")):
                curves[position] = row
            out["cif"] = curves
        services = requests["service"].to_numpy(dtype=object)[answer]
        for service in pd.unique(services):
            rows = np.flatnonzero(services == service)
            horizons = sorted(int(h) for h in HORIZON_DAYS) if ignore_support else sorted(int(h) for h in self.services.get(service, {}).get("horizons", []))
            if not horizons:
                out.loc[answer[rows], "status"] = LIMITED
                continue
            longest = max(horizons)
            upto = EDGES.index(float(longest)) + 1
            part = cif[rows][:, :upto]
            for h in horizons:
                out.loc[answer[rows], f"closed_within_{h}d"] = cif[rows][:, EDGES.index(float(h))]
            out.loc[answer[rows], "typical_days"] = median_days(part, EDGES[:upto])
            out.loc[answer[rows], "range_low_days"] = quantile_days(part, 0.1, EDGES[:upto])
            out.loc[answer[rows], "range_high_days"] = quantile_days(part, 0.9, EDGES[:upto])
            out.loc[answer[rows], "longest_horizon_days"] = float(longest)
        return out

    def table_at(self, step: pd.Timestamp) -> pd.DataFrame:
        """Forecasts for every service and neighborhood at one time step, computed once and kept.

        A single request costs tens of milliseconds when computed alone,
        almost all of it fixed overhead. Computing the whole table for a
        time step in one call costs little more, and every request in that
        step is then a lookup. The table comes from ``forecast``, so a
        looked-up answer is the same number a direct computation gives.

        A table that exists is handed out at once, whatever else is being
        computed: the lookup does not wait for the computation of another
        step. Tables are computed one at a time, and two requests for the
        same new step lead to one computation, because the second finds
        the table when its turn comes.
        """
        with self._lock:
            if step in self._tables:
                self._tables.move_to_end(step)
                return self._tables[step]
        with self._computing:
            with self._lock:                         # it may have been computed while this request waited its turn
                if step in self._tables:
                    self._tables.move_to_end(step)
                    return self._tables[step]
            names = list(self.services)
            places: List[Optional[str]] = [None] + self.neighborhoods
            requests = pd.DataFrame({"service": np.repeat(names, len(places)), "neighborhood": places * len(names), "opened_at": step})
            table = self.forecast(requests)
            table.index = pd.MultiIndex.from_arrays([requests["service"], requests["neighborhood"].fillna("")])
            with self._lock:
                self._tables[step] = table
                while len(self._tables) > TABLES_KEPT:
                    self._tables.popitem(last=False)
            return table

    # -- one request, as the API returns it ---------------------------------------------
    def options(self) -> Dict[str, Any]:
        return self.bundle.options

    def predict(self, service: str, neighborhood: Optional[str] = None, at: Optional[pd.Timestamp] = None, *,
                for_display: bool = False) -> Dict[str, Any]:
        # The duration and frequency decisions were replayed on full-precision curves.
        # Keep the historical internal API intact for existing callers.
        def number(value, places):
            return float(value) if for_display else round(float(value), places)

        if service not in self.services:
            raise UnknownOption("service", service)
        if neighborhood is not None and neighborhood not in self.neighborhoods:
            raise UnknownOption("neighborhood", neighborhood)
        moment = pd.Timestamp(at) if at is not None else boston_now()
        info = self.services[service]
        row = self.table_at(moment.floor(f"{TIME_STEP_MINUTES}min")).loc[(service, neighborhood or "")]
        status = str(row["status"])
        age = float(row["data_age_hours"])
        result: Dict[str, Any] = {
            "request": {"service": service, "neighborhood": neighborhood, "asked_at_boston_time": moment.strftime("%Y-%m-%dT%H:%M:%S")},
            "status": status,
            "model_version": self.bundle.model_version,
            "bundle_id": self.bundle.bundle_id,
            "data_cutoff_boston_time": self.bundle.data_cutoff.strftime("%Y-%m-%dT%H:%M:%S"),
            "data_age_hours": round(age, 1),
            "data_is_stale": bool(age > STALE_AFTER_HOURS),
            "estimate": None,
            "what_happened_so_far": None,
            "closure_kinds": info.get("closure_kinds"),
            "evidence": self.bundle.evidence.get(service),
            "notes": [],
            "official_311_url": OFFICIAL_311_URL,
        }
        if status == UNAVAILABLE:
            result["notes"].append("The City's data has not updated for several days, so no forecast is shown. Recent history may still help.")
            return result
        if status == UNSUPPORTED:
            result["notes"].append(info.get("reason") or "There are too few recent cases of this issue type to say anything reliable.")
            return result
        if status == LIMITED:
            # Two different reasons lead here, and a resident should be told which: too little history, or a missed accuracy check.
            result["held_back_after_accuracy_check"] = bool(info.get("held_back_by_policy"))
            result["what_happened_so_far"] = info.get("what_happened_so_far") or []
            result["notes"].append((info.get("reason") or "This issue type does not have enough history for a forecast.")
                                   + " The counts given are what has happened to recent cases so far. They are not a forecast.")
            return result

        horizons = sorted(int(h) for h in info["horizons"])
        longest = int(row["longest_horizon_days"])
        typical, low, high = float(row["typical_days"]), float(row["range_low_days"]), float(row["range_high_days"])
        horizon_notes = (self.bundle.options.get("release_policy") or {}).get("horizon_notes") or {}
        result["estimate"] = {
            # A horizon that has not been checked on reserved cases says so on the figure itself, not only in the notes.
            "closed_within": [{"days": h, "probability": number(row[f"closed_within_{h}d"], 3),
                               **({"validation": horizon_notes[str(h)]} if horizon_notes.get(str(h)) else {})} for h in horizons],
            "typical_days": None if np.isnan(typical) else number(typical, 2),
            "range_days": {
                "low": None if np.isnan(low) else number(low, 2),
                "high": None if np.isnan(high) else number(high, 2),
                "meaning": "About 8 in 10 similar cases are closed between the low and the high value. "
                           f"No high value means more than 1 in 10 were still open after {longest} days.",
            },
            "longest_horizon_days": longest,
        }
        if np.isnan(typical):
            result["notes"].append(f"Fewer than half of similar cases were closed within {longest} days, so no typical duration is shown.")
        for h in horizons:
            if horizon_notes.get(str(h)):
                result["notes"].append(horizon_notes[str(h)])
        if result["data_is_stale"]:
            result["notes"].append("The City's data behind this estimate is older than usual.")
        if neighborhood is None:
            result["notes"].append("This estimate was made without a selected neighborhood.")
        return result


# What the final evaluation decided, in a file that ships with this code. None switches the check off, which only
# tests and the historical replay do: they build bundles of other recipes that serve nobody.
FLOOR_FILE: Optional[Path] = Path(__file__).resolve().parents[1] / "release_floor.json"


def load_floor() -> Optional[Dict[str, Any]]:
    if FLOOR_FILE is None:  # explicitly scoped synthetic tests and historical replay
        return None
    from b311.ops.publish import strict_json
    try:
        floor = strict_json(Path(FLOOR_FILE).read_bytes())
    except (OSError, ValueError, RecursionError):
        raise BundleError("release floor is missing or unreadable") from None
    required = {"basis", "forecasts_released", "released_recipe", "limited_services",
                "longest_horizon_days", "labelled_horizons"}
    if (not isinstance(floor, dict) or set(floor) != required
            or type(floor["forecasts_released"]) is not bool
            or not isinstance(floor["basis"], str) or not floor["basis"].strip()
            or not ((isinstance(floor["released_recipe"], str) and floor["released_recipe"] in RECIPES)
                    or (floor["released_recipe"] is None and not floor["forecasts_released"]))
            or not isinstance(floor["limited_services"], list)
            or "Illegal Graffiti" not in floor["limited_services"]
            or any(not isinstance(s, str) or not s.strip() for s in floor["limited_services"])
            or type(floor["longest_horizon_days"]) is not int or floor["longest_horizon_days"] not in HORIZON_DAYS
            or not isinstance(floor["labelled_horizons"], list)
            or any(type(h) is not int or h not in HORIZON_DAYS or h > floor["longest_horizon_days"]
                   for h in floor["labelled_horizons"])):
        raise BundleError("release floor is incomplete or malformed")
    return floor


def check_floor(bundle: Bundle, floor: Optional[Dict[str, Any]]) -> None:
    """Refuse a bundle that would show more than the final evaluation released.

    This does not rely on the bundle's own policy or on the support rule.
    It looks at what the bundle would actually show.
    """
    if floor is None:
        return
    if not floor:
        raise BundleError("empty release floor")
    services = {s["name"]: s for s in bundle.options["services"]}
    shown = [name for name, s in services.items() if s.get("status") == SUPPORTED]
    if floor.get("released_recipe") and bundle.recipe != floor["released_recipe"]:
        raise BundleError(f"the bundle holds the recipe {bundle.recipe!r}, and the final evaluation released {floor['released_recipe']!r}")
    if not floor.get("forecasts_released", True) and shown:
        raise BundleError(f"the final evaluation released no forecast, and this bundle would show one for {len(shown)} issue types")
    for name in floor.get("limited_services") or []:
        if name in shown:
            raise BundleError(f"{name} must show counts only (final evaluation), and this bundle would show a forecast for it")
    longest = int(floor.get("longest_horizon_days") or max(int(h) for h in HORIZON_DAYS))
    too_long = sorted({int(h) for name in shown for h in services[name].get("horizons", []) if int(h) > longest})
    if too_long:
        raise BundleError(f"the final evaluation allows horizons up to {longest} days, and this bundle would show {too_long}")
    notes = (bundle.options.get("release_policy") or {}).get("horizon_notes") or {}
    for h in floor.get("labelled_horizons") or []:
        if any(int(h) in [int(x) for x in services[name].get("horizons", [])] for name in shown) and not notes.get(str(int(h))):
            raise BundleError(f"the {int(h)}-day figure must carry its label (not yet checked on reserved cases), and this bundle has none")


def check_return_scope(current: Bundle, previous: Bundle, *, pending_holds=()) -> None:
    """An emergency return must not broaden the current release or an operator hold."""
    try:
        actual = current.options.get("release_policy") or {}
        proposed = previous.options.get("release_policy") or {}
        held = set(pending_holds) | set(actual.get("limited_services") or {})
        held.update(row["name"] for row in current.options["services"] if row.get("held_back_by_policy"))
        labels = {int(day) for day, note in (actual.get("horizon_notes") or {}).items() if note}
        longest = actual.get("longest_horizon_days", 30)
        released = actual.get("forecasts_released", True)
        if (type(released) is not bool or type(longest) is not int
                or type(proposed.get("longest_horizon_days", 30)) is not int
                or proposed.get("longest_horizon_days", 30) > longest
                or (not released and proposed.get("forecasts_released", True) is not False)
                or not held <= set(proposed.get("limited_services") or {})):
            raise BundleError("An earlier bundle does not preserve current restrictions")
        check_floor(previous, {"forecasts_released": released, "limited_services": sorted(held),
                               "longest_horizon_days": longest, "labelled_horizons": sorted(labels)})
    except (AttributeError, TypeError, KeyError, ValueError, OverflowError):
        raise BundleError("The existing restrictions could not be verified") from None


def is_invented_bundle(bundle: Bundle) -> bool:
    """Only the marked fixture using the counting model may run in the isolated preview."""
    manifest = bundle.manifest
    files = manifest.get("files")
    return (invented_metadata(manifest.get("model_version"), manifest.get("recipe"), manifest.get("provenance"))
            and bundle.legacy is None and bundle.trees_text is None and manifest.get("trees") is None
            and isinstance(files, dict)
            and {*REQUIRED_FILES, "curves.json"} <= set(files) <= {*REQUIRED_FILES, "curves.json", "open_requests.json"})


def release_check(predictor: Predictor, *, isolated_preview: bool = False) -> Dict[str, Any]:
    """What a bundle must pass before it serves anyone: every supported service returns a complete, valid forecast.

    Curves are checked for being probabilities that never decrease
    (inside ``forecast``). Used by the web service before it swaps bundles
    and by the daily job before it publishes one.
    """
    if isolated_preview is False:
        check_floor(predictor.bundle, load_floor())
    elif isolated_preview is not True or not is_invented_bundle(predictor.bundle):
        raise BundleError("The isolated preview requires a verified invented bundle")
    supported = [s["name"] for s in predictor.bundle.options["services"] if s.get("status") == SUPPORTED]
    policy = predictor.bundle.options.get("release_policy") or {}
    if not supported and policy.get("forecasts_released") is False:
        # The evaluation released no forecast. The bundle then serves counts only, and that is what is checked.
        limited = [s["name"] for s in predictor.bundle.options["services"] if s.get("status") == LIMITED]
        if not limited:
            raise BundleError("the bundle has nothing to show: no forecast is released and no service has counts")
        answer = predictor.predict(limited[0], None, predictor.bundle.data_cutoff + pd.Timedelta(hours=4))
        if answer["estimate"] is not None or not answer["what_happened_so_far"]:
            raise BundleError("a service held back by the release policy did not return counts only")
        return {"services_checked": 0, "counts_only": len(limited)}
    if not supported:
        raise BundleError("the bundle supports no service")
    moment = predictor.bundle.data_cutoff + pd.Timedelta(hours=4)
    table = predictor.forecast(pd.DataFrame({"service": supported, "neighborhood": None, "opened_at": moment}))
    if (table["status"] != SUPPORTED).any() or table["closed_within_1d"].isna().any():
        raise BundleError("a supported service returned no forecast in the release check")
    columns = [c for c in table.columns if c.startswith("closed_within_")]
    values = table[columns].to_numpy(dtype="float64")
    filled = np.where(np.isnan(values), np.nanmax(values, axis=1, keepdims=True), values)
    if (np.diff(filled, axis=1) < -1e-9).any():
        raise BundleError("a later horizon is less likely than an earlier one")
    predictor.predict(supported[0], None, moment)              # the response builder works too
    return {"services_checked": len(supported)}
