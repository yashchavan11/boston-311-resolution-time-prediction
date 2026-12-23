"""The workload of the team and the department behind a request, as known each morning.

The released model is told the state of the system at three levels: the
request's own service, its neighborhood, and the whole city. That is 39
numbers: how many requests are open, how many arrived and were closed in
the last 7 and 28 days, how long closures took, and the share closed
within 1, 3, 7, 14 and 30 days.

Work is not shared out at any of those levels. It is shared out by team.
Public Works Code Enforcement handles trash storage, trash put out early,
dumping, weeds and blocked sidewalks. A surge in one of them is more work
for the same inspectors, and the service-level numbers of the other four
do not show it. The City's file names the department and the team of
every case, so the same numbers can be counted at those two levels.

Which team a NEW request will get is not known when it is filed. What is
known is which team has handled the service so far:

usual team, usual department
    the team and the department named on most of the service's first 30
    requests. It is used only for a request filed after those 30 were on
    record, so nothing about later cases decides it. Before that the new
    numbers are missing, and the trees handle a missing value.

The numbers are then the product's own, counted by its own code
(``b311.features.build_state``), with every case counted under the usual
team of its service. A case is never counted under the team written on
that case: the file shows only today's team, and a team changed after
the fact would carry the future into the past. For each request they are
read at the morning cutoff the product already uses.

New inputs (24)
---------------
team_*, dept_*            open now, opened and closed in 7 and 28 days, mean log days to close, and the
                          share closed within 1, 3, 7, 14 and 30 days: the eleven numbers the product
                          has per neighborhood, per usual team and per usual department
svc_share_of_team_open    the service's open requests as a share of its team's
team_days_of_backlog      the team's open requests divided by its closures per day over the last 7 days

Three questions
---------------
already told?     how well the existing inputs predict each new one (``redundancy.csv``). A new number
                  that the old ones predict almost exactly can add little. A model is fitted on the
                  requests of every other calendar week and checked on the weeks in between, so that it
                  is asked about the same months it learned from and not about a later, busier period.
                  Twice: from the 39 state numbers alone, and from all 51 inputs of the release, which
                  add the service, the neighborhood and the clock.
a simple split    the locked counting curve split by whether the usual team's intake this week is
                  low, usual or high against its own last four weeks (``load_split.csv``)
the trees         refitted with the new inputs: ``tree_challenger.py``, variants ``unit_state`` and
                  ``everything``

Tables in reports/request_signals/department_state/
---------------------------------------------------
units.csv          every usual team with its department, its services and its requests
redundancy.csv     for each new input, the share of its variation that the existing inputs already explain
load_split.csv     the counting split by the usual team's load, against the locked comparator

Run:  python benchmarks/request_signals/department_state.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.features import HORIZON_DAYS, STATE_COLUMNS, build_state, daily_cutoffs, effective_cutoff, state_feature_names
from benchmarks.request_signals import common

FOLDER = common.REPORTS / "department_state"
FIRST_CASES = 30
UNKNOWN_UNIT = "(not yet known)"
UNIT_COLUMNS = [c for c in STATE_COLUMNS if c != "history_days"] + [f"rate_{int(h)}d" for h in HORIZON_DAYS]
LEVELS = (("team", "team_raw"), ("dept", "department_raw"))
NEW_COLUMNS = [f"{prefix}_{column}" for prefix, _ in LEVELS for column in UNIT_COLUMNS] + ["svc_share_of_team_open", "team_days_of_backlog"]


def usual_unit(cases: pd.DataFrame, column: str, first_cases: int = FIRST_CASES) -> pd.DataFrame:
    """For each service, the unit named on most of its first ``first_cases`` requests, and the moment the last of them was filed.

    Returns a table indexed by service with ``unit`` and ``known_from``. A service with fewer requests than that has no row.
    """
    frame = pd.DataFrame({"service": cases["service_raw"].astype("object").fillna("unknown").to_numpy(),
                          "unit": cases[column].astype("object").fillna("(no unit named)").to_numpy(),
                          "opened_at": pd.to_datetime(cases["opened_at"]).to_numpy()})
    frame = frame.sort_values(["service", "opened_at"], kind="stable")
    frame["order"] = frame.groupby("service").cumcount()
    first = frame[frame["order"] < first_cases]
    rows = []
    for service, part in first.groupby("service", sort=True):
        if len(part) < first_cases:
            continue
        counts = part["unit"].value_counts()
        top = sorted(counts[counts == counts.max()].index)[0]          # a tie is broken by name, so the result does not depend on row order
        rows.append({"service": service, "unit": top, "known_from": part["opened_at"].max()})
    return pd.DataFrame(rows, columns=["service", "unit", "known_from"]).set_index("service")


def unit_features(cases: pd.DataFrame, development_end: pd.Timestamp, column: str, prefix: str, first_cases: int = FIRST_CASES) -> pd.DataFrame:
    """The state of each request's usual unit at the request's own morning cutoff. One row per case, in the order of ``cases``."""
    cases = cases.reset_index(drop=True)
    service = cases["service_raw"].astype("object").fillna("unknown")
    units = usual_unit(cases, column, first_cases)
    key = service.map(units["unit"]).fillna(UNKNOWN_UNIT)
    cutoffs = daily_cutoffs(cases["opened_at"].min(), development_end)
    # The product's own arithmetic, with the usual unit standing where the neighborhood stands.
    state = build_state(cases.assign(neighborhood=key.to_numpy()), cutoffs, valid_until=development_end)
    opened = pd.to_datetime(cases["opened_at"])
    cutoff = effective_cutoff(opened, state)
    picked = state.neighborhood.reindex(pd.MultiIndex.from_arrays([cutoff, key]))
    out = pd.DataFrame({f"{prefix}_{c}": picked[c].to_numpy() for c in UNIT_COLUMNS})
    # A request counts on the mapping only once the service's first cases were on record by its cutoff.
    known_from = service.map(units["known_from"])
    not_yet = (known_from.isna() | (cutoff.to_numpy() <= known_from.to_numpy())).to_numpy()
    out.loc[not_yet, :] = np.nan
    out.index = cases.index
    return out


def new_inputs(prep) -> pd.DataFrame:
    """All 24 new inputs for every development case, aligned to ``prep.cases``."""
    parts = [unit_features(prep.cases, prep.development_end, column, prefix) for prefix, column in LEVELS]
    out = pd.concat(parts, axis=1)
    svc_open = prep.features["svc_open_now"].to_numpy(dtype=float)
    team_open = out["team_open_now"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["svc_share_of_team_open"] = np.where(team_open > 0, svc_open / team_open, np.nan)
        per_day = out["team_closed_7d"].to_numpy(dtype=float) / 7.0
        out["team_days_of_backlog"] = np.where(per_day > 0, team_open / per_day, np.nan)
    return out[NEW_COLUMNS]


def load_class(opened_7d: np.ndarray, opened_28d: np.ndarray, low: float = 0.8, high: float = 1.25) -> np.ndarray:
    """0 low, 1 usual, 2 high: this week's intake of the usual team against a quarter of its last four weeks. 3 where it is not known."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.asarray(opened_7d, dtype=float) / (np.asarray(opened_28d, dtype=float) / 4.0)
    code = np.where(ratio < low, 0, np.where(ratio > high, 2, 1))
    return np.where(np.isfinite(ratio), code, 3).astype("int64")


def main() -> int:
    import lightgbm as lgb

    from benchmarks.request_signals.baselines import current_mix_weights, supportable_status
    from benchmarks.request_signals.common import REFERENCE
    from benchmarks.request_signals.counting import Level, Replay, brier_at, primary_loss

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    cases = prep.cases
    extra = new_inputs(prep)
    FOLDER.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ the units
    service = cases["service_raw"].astype("object").fillna("unknown")
    team_of = usual_unit(cases, "team_raw"); dept_of = usual_unit(cases, "department_raw")
    per_service = pd.DataFrame({"requests": service.value_counts()})
    per_service["team"] = team_of["unit"]; per_service["department"] = dept_of["unit"]
    per_service = per_service.dropna(subset=["team"])
    actual_team = cases["team_raw"].astype("object").fillna("(no unit named)")
    agree = (service.map(team_of["unit"]) == actual_team)
    units = per_service.reset_index(names="service").groupby(["department", "team"]).agg(services=("service", "count"), requests=("requests", "sum")).reset_index()
    units["share_of_cases_handled_by_the_usual_team"] = [float(agree[(service.map(team_of["unit"]) == t).to_numpy()].mean()) for t in units["team"]]
    units = units.sort_values("requests", ascending=False)
    common.write(units.round(4), FOLDER, "units")
    print(units.round(3).to_string(index=False), flush=True)
    print(f"requests whose service has a usual team: {float(service.isin(team_of.index).mean()):.1%}; "
          f"handled by that team in the end: {float(agree[service.isin(team_of.index).to_numpy()].mean()):.1%}", flush=True)

    # ------------------------------------------------------------------ already told by the existing 39?
    stored = common.stored_forecasts("e4_strategies", [REFERENCE])
    rows = stored[REFERENCE].index.to_numpy()
    opened = cases["opened_at"].iloc[rows].reset_index(drop=True)
    existing = state_feature_names()
    everything = prep.features.iloc[rows].reset_index(drop=True).copy()
    for column in ("service", "neighborhood"):
        everything[column] = everything[column].astype("category")
    inputs = {"explained_by_the_existing_39": everything[existing], "explained_by_all_51_inputs": everything}
    odd_week = (opened.dt.isocalendar().week.to_numpy() % 2 == 1)               # fit on every other calendar week, check on the weeks in between
    red = []
    for column in NEW_COLUMNS:
        y = extra[column].iloc[rows].reset_index(drop=True)
        ok = y.notna().to_numpy()
        train, test = ok & odd_week, ok & ~odd_week
        if train.sum() < 500 or test.sum() < 500:
            continue
        row = {"new_input": column, "requests_checked": int(test.sum()), "missing_share": float(1.0 - ok.mean())}
        for label, x in inputs.items():
            model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.1, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.8, random_state=42, n_jobs=8, verbose=-1).fit(x[train], y[train])
            predicted = model.predict(x[test])
            residual = float(np.sum((y[test] - predicted) ** 2)); total = float(np.sum((y[test] - y[test].mean()) ** 2))
            row[label] = 1.0 - residual / total if total > 0 else np.nan
        red.append(row)
    redundancy = pd.DataFrame(red).sort_values("explained_by_all_51_inputs")
    common.write(redundancy.round(4), FOLDER, "redundancy")
    print(redundancy.round(3).to_string(index=False), flush=True)

    # ------------------------------------------------------------------ a simple split by the usual team's load
    supportable = supportable_status(prep)[rows] == "supported"
    svc = service.iloc[rows].to_numpy()
    replay = Replay(prep, rows)
    kind, part, hood = replay.day_kind_level(), replay.part_of_day_level(), replay.column_level("neighborhood", cases["neighborhood"])
    load = Level("team load", load_class(extra["team_opened_7d"].to_numpy(), extra["team_opened_28d"].to_numpy()), 4)
    base = {"primary": replay.nested([], recent_half_life=28.0, recent_strength=200.0), "short": replay.nested([kind, part, hood])}
    split = {"primary": replay.nested([load], recent_half_life=28.0, recent_strength=200.0), "short": replay.nested([load, kind, part, hood])}

    def losses(curves, horizon):
        if horizon is None:
            return primary_loss(curves["primary"], prep, rows)
        return brier_at(curves["short" if horizon < 1 else "primary"], prep, rows, horizon)

    out_rows = []
    for label, horizon in (("primary", None), ("8 hours", 8 / 24), ("1 day", 1.0), ("7 days", 7.0)):
        la, lb = losses(split, horizon), losses(base, horizon)
        known = ~np.isnan(lb) & supportable
        weights, _ = current_mix_weights(svc, opened, supportable, known)
        for population, mask, w in (("supportable", known, np.ones(len(rows))), ("current mix", known & (weights > 0), weights)):
            r = common.paired_weighted(la[mask], lb[mask], w[mask], opened[mask])
            out_rows.append({"split": "usual team's intake this week: low, usual, high", "question": label, "population": population, "requests": int(mask.sum()),
                             "without": r["reference"], "difference_pct": r["difference_pct"], "ci_low_pct": r["ci_low_pct"], "ci_high_pct": r["ci_high_pct"]})
    load_table = pd.DataFrame(out_rows)
    common.write(load_table, FOLDER, "load_split")
    print(load_table.round(3).to_string(index=False), flush=True)
    counts = pd.Series(load.code[rows]).map({0: "low", 1: "usual", 2: "high", 3: "not known"}).value_counts()
    print("scored requests by the usual team's load:", counts.to_dict(), flush=True)

    best = load_table[(load_table["question"] == "primary")].set_index("population")["difference_pct"].to_dict()
    common.record_run("department_state", prep.snapshot, {"first_cases": FIRST_CASES, "levels": [c for _, c in LEVELS], "new_inputs": len(NEW_COLUMNS)},
                      {"load_split_primary_pct": best, "median_explained_by_the_existing_39": float(redundancy["explained_by_the_existing_39"].median()),
                       "median_explained_by_all_51_inputs": float(redundancy["explained_by_all_51_inputs"].median())},
                      time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
