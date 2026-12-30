"""Frozen, private reference forecasts for already-open cases. No networking or identifier input."""

from __future__ import annotations

import json
import threading

import numpy as np
import pandas as pd

from b311.clock import local_to_utc
from b311.features import UNKNOWN, calendar_features, information_cutoff
from b311.models import HazardGBM, time_slot
from b311.target import BIN_EDGES_DAYS

from .conditional import historical_gate
from .ensemble import PRIMARY, check, probabilities
from .inputs import TextState, bands, clock_features, predict_experts, waiting_features
from .domain import BOSTON, UTC


def day_kind(wall: pd.Timestamp) -> int:
    today = calendar_features(pd.Series([wall, wall + pd.Timedelta(days=1)]))
    dow = wall.dayofweek
    if dow == 6 or today.iloc[0]["is_holiday"]:
        return 3
    if dow == 5:
        return 2
    return 1 if dow == 4 or today.iloc[1]["is_holiday"] else 0


def release_age(wall):
    """Clock age *within* a simulated historical daily publication cycle."""
    times = pd.Series([wall])
    ages = local_to_utc(times) - local_to_utc(information_cutoff(times))
    return ages.iloc[0].total_seconds() / 3600.


class Structural:
    """Joint tree and same-slot counts with a fixed, area-unspecified history template."""

    def __init__(self, arrays):
        import lightgbm

        self.meta = json.loads(arrays["meta"].tobytes())
        self.slot = arrays["slot"]
        self.state = arrays["state"]
        self.trees = HazardGBM()
        self.trees.feature_columns = self.meta["features"]
        self.trees.categories = self.meta["categories"]
        self.trees.max_bin_seen = int(self.meta["max_bin_seen"])
        self.trees.booster = lightgbm.Booster(model_str=arrays["gbm"].tobytes().decode())
        self.roster = self.meta["roster"]
        check(self.meta["history"] == "pre-reserve" and "Illegal Graffiti" not in self.roster)
        check(self.state.shape[0] == self.slot.shape[0] and self.slot.shape[1:] == (3, 3))
        check(all(arrays["allowed"][i] for i in self.roster.values()))

    def forecast(self, service, wall, *, neighborhood=None):
        index = self.roster[service]
        if neighborhood is not None:
            check(type(neighborhood) is str and neighborhood in self.meta["categories"]["neighborhood"])
        frame = pd.DataFrame([self.state[index]], columns=self.meta["numerical"])
        for field, value in calendar_features(pd.Series([wall])).items():
            frame[field] = value
        frame["state_age_hours"] = release_age(wall)
        frame["service"] = service
        # A known category alone never changes the stored historical workloads.
        frame["neighborhood"] = UNKNOWN if neighborhood is None else neighborhood
        frame["from_legacy_system"] = 0.
        key = time_slot(frame)[0]
        column = self.meta["slot_order"].index(key)
        positions = [BIN_EDGES_DAYS.index(day) for day in (1., 3., 7.)]
        tree = self.trees.predict_cif(frame)[:, positions]
        out = .5 * (tree + self.slot[index, column])
        probabilities(out)
        return out


class HistoricalModel:
    """Only grouped reference state and learned parameters are loaded."""

    def __init__(self, reference, model, encoder, clean):
        self.ref = reference
        self.roster = frozenset(reference.roster) | {"Illegal Graffiti"}
        self.encoder = encoder
        self.clean = clean
        self.lock = threading.Lock()
        self.history = {name[5:]: value for name, value in model.items() if name.startswith("wait_")}
        self.daypart = model["part"]
        self.workload = model["pressure"]
        self.entries = {}
        self.meta = json.loads(model["info"].tobytes())
        check(self.meta["cutoff"] == "2026-11-22 08:30" and self.meta["purpose"] == "local-research")
        for key in ("intake", "remaining"):
            item = {k[len(key)+1:]: v for k, v in model.items() if k.startswith(key + "_")}
            active = self.meta["method"][key]
            check(active in ("adaptive", "incumbent", "withhold"))
            if active != "adaptive":
                check(not item)
                self.entries[key] = (active, (), None, None, None)
                continue
            transforms = TextState(item["center"], bool(item["enabled"][0]))
            branches = {arm: {"beta": item[arm + "_beta"], "map": item[arm + "_map"]}
                        for arm in ("clock", "presence", "bert")}
            weights = item["weights"]
            names = tuple(a for a in PRIMARY if key == "intake" or a != "daypart")
            check(weights.shape == (len(names),) and np.isfinite(weights).all() and (weights >= 0).all())
            check(abs(weights.sum() - 1) < 1e-9)
            self.entries[key] = (active, names, weights, branches, transforms)

    def forecast(self, observation, moment, *, allow_words=False):
        if not self.lock.acquire(timeout=10):
            return {"reason": "quality"}
        try:
            return self._forecast(observation, moment, allow_words=allow_words)
        finally:
            self.lock.release()

    def intake_deadlines(self, observation, *, allow_words=False, neighborhood=None):
        """Internal probabilities for a reviewed selector. Never a public response."""
        if not self.lock.acquire(timeout=10):
            return {"reason": "quality"}
        try:
            return self._forecast(observation, "intake", allow_words=allow_words,
                                  neighborhood=neighborhood, include_deadlines=True)
        finally:
            self.lock.release()

    def _forecast(self, obs, mode, *, allow_words=False, neighborhood=None, include_deadlines=False):
        check(mode in self.entries)
        check(mode == "intake" or (neighborhood is None and not include_deadlines))
        if obs.service not in self.ref.roster:
            return {"reason": "support"}
        activation, experts, weights, fits, transform = self.entries[mode]
        if mode == "intake" and activation == "adaptive" and allow_words is not True:
            activation = "incumbent"
        i = self.ref.roster[obs.service]
        start = obs.filed.astimezone(BOSTON)
        now = obs.checked.astimezone(BOSTON)
        age = (obs.checked.astimezone(UTC) - obs.filed.astimezone(UTC)).total_seconds() / 3600.
        check((mode == "intake" and 5 / 60 <= age < 1) or (mode == "remaining" and 1 <= age <= 720))
        wall = pd.Timestamp(start.replace(tzinfo=None)).floor("5min")
        dow = np.array([start.weekday()])
        minute = np.array([start.hour * 60 + (start.minute // 5) * 5])
        group = np.array([i])
        known = {}
        if mode == "intake":
            kind = np.array([day_kind(wall)])
            p = self.daypart[group, kind, bands(minute)]
            known["daypart"] = p
            if neighborhood is None:
                known["incumbent"] = self.ref.forecast(obs.service, wall)
            else:
                known["incumbent"] = self.ref.forecast(obs.service, wall, neighborhood=neighborhood)
            clock = clock_features(dow, kind, minute, p, self.workload[group])
        else:
            status, mean, survival = historical_gate(i, start.weekday(), age, self.history)
            if status != "ready":
                return {"reason": status}
            p = mean[None]
            known["incumbent"] = p
            clock = clock_features(dow, np.array([day_kind(pd.Timestamp(now.replace(tzinfo=None)))]),
                                   minute, p, self.history["final_pressure"][group])
            clock = waiting_features(clock, np.array([age]), np.array([survival]), np.array([now.weekday()]),
                                     np.array([now.hour * 60 + (now.minute // 5) * 5]))
        if activation == "withhold":
            return {"reason": "quality"}
        used = False
        if activation == "adaptive":
            # The request adapter already minimized this text once.
            content = obs.words if mode == "intake" else ""
            used = bool(content and transform.enabled and weights[experts.index("bert")] > 1.e-8)
            present = np.array([bool(content)])
            vectors = self.encoder([content]) if used else np.zeros((1, 768), np.float16)
            check(vectors.shape == (1, 768) and np.isfinite(vectors).all())
            known.update(predict_experts(fits, transform, clock, present, vectors, group, p))
            curve = np.stack([known[name] for name in experts], axis=2) @ weights
        else:
            curve = known["incumbent"]
        probabilities(curve)
        if include_deadlines:
            used_area = neighborhood is not None and (
                activation == "incumbent" or weights[experts.index("incumbent")] > 1.e-8)
            return {"reason": "ready", "probabilities": tuple(map(float, curve[0])),
                    "method": activation, "used_text": used, "used_area": bool(used_area)}
        return {"reason": "ready", "week": float(curve[0, 2]), "method": activation, "used_text": used}
