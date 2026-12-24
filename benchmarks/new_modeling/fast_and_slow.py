"""Why do some requests close quickly while others stay open exceptionally long, and does it help to model the two apart?

Two questions of Yash's decision of 24 December 2026, section 8. The work on requests that are already open belongs to the
request-signals research. This script asks only what can be said at filing.

PART 1. WHY
Requests watched for at least 30 days, in services with at least 300 of them. "Quick" is closed within a day. "Long" is not
closed within 30 days.
    what_becomes.csv      What becomes of a request, service by service: closed within an hour, a day, a week, a month, later,
                          handed to another queue, or still open.
    how_closed.csv        What the City writes when it closes a request, by how long it took: resolved, or noted (acknowledged, with
                          no work recorded).
    what_explains.csv     Inside a service, how much of the difference between quick and other requests, and between long and other
                          requests, goes with each thing the file records, beyond what chance would show? Some of it is known at
                          filing. Some is known only afterwards (the team on record, what became of other requests filed that week)
                          and says where the rest lies, not what could be forecast.
    predictable.csv       All of it together: a trained model scored on requests held out at random. It may learn from requests filed
                          at the same time as the ones it is scored on, so it is a generous upper limit, and not a forecast.
    clean_up_days.csv     Are old requests closed one by one, or many of a service on one day?

PART 2. APART
A forecast can be split: the chance that a request is closed within 30 days at all (the level), and how fast it is closed if it
is (the shape). Each can then learn from its own requests and its own inputs.
    apart.csv             The product's primary metric and the 30-day question, for every way of putting level and shape together,
                          against the released model.
    split_or_not.csv      The split itself: the same learner with the same inputs, with and without it.

What would count as a meaningful improvement was committed before the first run: at least 2% better than the released model (the
evaluation plan's bar for a different recipe) on the primary metric or on the 30-day question, on all requests or on answered ones,
with an interval that excludes zero. The candidates are the ones listed in ``CANDIDATES``. No setting is tuned.

Development requests only. The forecasts of part 2 are made for eight two-week windows from 3 August to 22 November 2026 by models
that saw nothing after each window began. Exploratory.

Run:  python benchmarks/new_modeling/fast_and_slow.py
      python benchmarks/new_modeling/fast_and_slow.py --rehearse    outcomes shuffled within the week of filing, nothing shown
"""
import argparse
import sys
import time as clock
from pathlib import Path
from typing import Dict, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.asof import cutoff_to_utc
from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.features import daily_cutoffs, information_cutoff
from b311.models import CAREFUL_GBM, DEFAULT_GBM, TIME_SLOTS, time_slot
from b311.target import BIN_EDGES_DAYS, CLOSED, COMPETING
from benchmarks.new_modeling.common import (
    OUTPUTS, RELEASED, REPORTS, SLOT_CURVE, TREES, SmallGroupFound, load_development, load_new_system, paired, record_run, request_status, rule as small_groups, say, show, snapshot_of,
    stored_forecasts, write,
)
from benchmarks.new_modeling.recoverable import Groups, publish, safe_split
from benchmarks.next_model.tracking import DAY_NS, N_BINS, CountingReplay, curves, cutoffs_ns, group_chances, utc_ns

FOLDER = REPORTS / "fast_and_slow"
EDGES = [float(e) for e in BIN_EDGES_DAYS]
HORIZONS, PRIMARY, MONTH = (1, 3, 7, 14, 30), (1, 3, 7), 30
EDGE = {h: EDGES.index(float(h)) for h in HORIZONS}
MIN_SERVICE = 300                                  # requests watched for 30 days before a service takes part in part 1
SERVICE_PRIOR, SLOT_PRIOR = 20.0, 50.0             # the release settings
AREA_PRIOR, RECENT_HALF_LIFE, RECENT_STRENGTH = 50.0, 28.0, 200.0
LEARNER = dict(DEFAULT_GBM, **CAREFUL_GBM, objective="binary", num_threads=8)          # the project's settings for boosting from a counted curve
LEARNER.pop("num_class", None)
ROUNDS, SHUFFLES, CROSS = 200, 5, 5
WAYS = ("closed within an hour", "closed in an hour to a day", "closed in 1 to 7 days", "closed in 7 to 30 days", "closed after more than 30 days", "handed to another queue", "still open")
PARTS_OF_DAY = ((0, 6, "night"), (6, 9, "early morning"), (9, 12, "morning"), (12, 15, "early afternoon"), (15, 18, "late afternoon"), (18, 24, "evening"))
CANDIDATES = {
    # counting alone, then averaged with the released model's trees as the release does
    "level by neighborhood, shape by time slot": "how many are ever closed may depend on the place, how fast on the hour",
    "level from the long run, shape from recent weeks": "the share that is never closed soon moves slowly, the pace moves fast",
    "level from recent weeks, shape from the long run": "the other way round",
    # trained parts
    "trained level, released shape": "a model of its own for whether a request is closed within 30 days",
    "released level, trained shape": "a model of its own for the pace of those that are",
    "trained level, trained shape": "both",
    "released model and trained level and shape, averaged": "both, averaged with the released model",
}


# ---------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------

def ways(time_days: np.ndarray, state: np.ndarray) -> np.ndarray:
    """What became of each request, as one of ``WAYS``."""
    closed = state == CLOSED
    return np.select([state == COMPETING, closed & (time_days <= 1 / 24), closed & (time_days <= 1), closed & (time_days <= 7), closed & (time_days <= MONTH), closed],
                     [WAYS[5], WAYS[0], WAYS[1], WAYS[2], WAYS[3], WAYS[4]], default=WAYS[6]).astype(object)


def beyond_chance(y: np.ndarray, service: np.ndarray, group: np.ndarray, rng: np.random.Generator, shuffles: int = SHUFFLES) -> float:
    """Share of the difference between requests of the same service that goes with ``group``, beyond what groups this size show by chance.

    Many small groups explain something of any outcome, even a shuffled one. So the outcomes are shuffled inside each service, the
    same share is computed again, and the average of the shuffled shares is taken off.
    """
    cell = pd.factorize(pd.Series(service).astype(str) + "|" + pd.Series(group).astype(str))[0]
    outer = pd.factorize(pd.Series(service))[0]
    size, size_outer = np.bincount(cell), np.bincount(outer)

    def share(values: np.ndarray) -> float:
        inner_mean, outer_mean = np.bincount(cell, weights=values) / size, np.bincount(outer, weights=values) / size_outer
        left = float(((values - outer_mean[outer]) ** 2).mean())
        return float(((inner_mean[cell] - outer_mean[outer]) ** 2).mean()) / left if left > 0 else 0.0

    order = np.argsort(outer, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(size_outer)])
    by_chance = []
    for _ in range(shuffles):
        mixed = np.empty(len(y))
        for a, b in zip(bounds[:-1], bounds[1:]):
            mixed[order[a:b]] = rng.permutation(y[order[a:b]])
        by_chance.append(share(mixed))
    return (share(np.asarray(y, dtype="float64")) - float(np.mean(by_chance))) / max(1.0 - float(np.mean(by_chance)), 1e-9)


# ---------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------

def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype="float64"), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def put_together(level: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Closing chances at each horizon from the chance of closing within the last one and the shares of those that close by each. Never falls, never above the level."""
    shape = np.clip(np.maximum.accumulate(np.asarray(shape, dtype="float64"), axis=1), 0.0, 1.0)
    return np.asarray(level, dtype="float64")[:, None] * shape


def shape_of(curve: np.ndarray) -> np.ndarray:
    """Of those said to close by the last horizon, the share said to close by each."""
    return curve / np.maximum(curve[:, -1:], 1e-6)


def boosted(design: pd.DataFrame, y: np.ndarray, start: np.ndarray, rows: np.ndarray, ask: np.ndarray, categories: Sequence[str], seed: int = 42) -> np.ndarray:
    """A yes/no model that begins at a counted chance (``start``) and learns only what to change about it. Returns its chances for the rows ``ask``."""
    import lightgbm as lgb
    params = dict(LEARNER, seed=seed, bagging_seed=seed, feature_fraction_seed=seed)
    data = lgb.Dataset(design.iloc[rows], label=y[rows], init_score=logit(start[rows]), categorical_feature=list(categories), free_raw_data=True)
    raw = lgb.train(params, data, num_boost_round=ROUNDS).predict(design.iloc[ask], raw_score=True) + logit(start[ask])
    return 1.0 / (1.0 + np.exp(-raw))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehearse", action="store_true", help="shuffle the outcomes, write outside the repository, show nothing")
    rehearsal = parser.parse_args(argv).rehearse
    folder = OUTPUTS / "rehearsal" / "fast_and_slow" if rehearsal else FOLDER
    tell = (lambda text: None) if rehearsal else say
    display = (lambda *args, **kwargs: None) if rehearsal else show

    started = clock.time()
    dev = load_development(log=lambda m: tell(m))
    snapshot = snapshot_of(dev)
    prep = load_new_system(dev, log=lambda m: None)
    cases, features = prep.cases, prep.features
    opened = cases["opened_at"]
    assert opened.max() < FINAL_HOLDOUT_START
    time_days, state, follow = (prep.outcomes[c].to_numpy() for c in ("time_days", "state", "follow_up_days"))
    note = cases["closure_class"].astype(str).to_numpy()
    if rehearsal:
        rng, order = np.random.default_rng(0), np.arange(len(cases))
        weeks = opened.dt.to_period("W").astype(str).reset_index(drop=True)
        for index in weeks.groupby(weeks).groups.values():
            order[np.asarray(index)] = rng.permutation(np.asarray(index))
        time_days, state, note = np.minimum(time_days[order], follow), state[order], note[order]
    text = lambda column: cases[column].astype("object").where(cases[column].notna(), "unknown").astype(str).to_numpy()
    service, closed_after = text("service_raw"), np.where(state == CLOSED, time_days, np.inf)
    groups = Groups(len(cases))

    # ================================================================ part 1: why
    watched = follow >= MONTH
    sizes = pd.Series(service[watched]).value_counts()
    named = sorted(name for name, n in sizes.items() if n >= MIN_SERVICE and name != "unknown")
    inside = watched & np.isin(service, named)
    became = ways(time_days, state)
    table_rows = []
    for name in ["all of them"] + sorted(named, key=lambda s: -sizes[s]):
        part = inside & ((service == name) if name != "all of them" else True)
        counts = {way: int((became[part] == way).sum()) for way in WAYS}
        table_rows.append({"service": name, "_requests": int(part.sum()), **safe_split(counts, int(part.sum()))})
    becomes = pd.DataFrame(table_rows)
    display(write(becomes, folder, "what_becomes"), view_of="fast_and_slow/what_becomes.csv", title=f"WHAT BECOMES OF A REQUEST ({len(named)} services, requests watched for at least 30 days)")

    bands = (("within an hour", 0.0, 1 / 24), ("an hour to a day", 1 / 24, 1.0), ("1 to 7 days", 1.0, 7.0), ("7 to 30 days", 7.0, 30.0), ("more than 30 days", 30.0, np.inf))
    table_rows = []
    for label, low, high in bands:
        part = inside & (state == CLOSED) & (time_days > low if low > 0 else True) & (time_days <= high)
        kinds = {"resolved": int((note[part] == "resolved").sum()), "noted": int((note[part] == "noted").sum()), "not_stated": int((~np.isin(note[part], ("resolved", "noted"))).sum())}
        table_rows.append({"closed": label, "requests": int(part.sum()), "_group": groups.add("how_closed", label, np.flatnonzero(part)), **safe_split(kinds, int(part.sum()))})
    display(publish(pd.DataFrame(table_rows), folder, "how_closed", groups, "requests"), view_of="fast_and_slow/how_closed.csv", title="WHAT THE CITY WRITES WHEN IT CLOSES A REQUEST, by how long it took")

    hour, weekday = opened.dt.hour.to_numpy(), opened.dt.dayofweek.to_numpy()
    part_of_day = np.select([(hour >= a) & (hour < b) for a, b, _ in PARTS_OF_DAY], [name for _, _, name in PARTS_OF_DAY], default="").astype(object)
    neighborhood, week, day = text("neighborhood"), opened.dt.to_period("W").astype(str).to_numpy(), opened.dt.strftime("%Y-%m-%d").to_numpy()
    together = lambda *columns: np.array(["|".join(map(str, values)) for values in zip(*columns)], dtype=object)
    recorded = (("known at filing", "part of the day", part_of_day), ("known at filing", "part of the day and weekday", together(part_of_day, weekday)), ("known at filing", "neighborhood", neighborhood),
                ("known at filing", "how it was reported", text("channel")), ("known afterwards", "the team on record", text("team_raw")), ("known afterwards", "others filed the same week", week),
                ("known afterwards", "others filed the same day", day), ("known afterwards", "others filed the same week in the same neighborhood", together(week, neighborhood)))
    questions = {"quick": (closed_after <= 1.0).astype("float64"), "long": (closed_after > MONTH).astype("float64")}
    rng = np.random.default_rng(20261224)
    table_rows = []
    for question, y in questions.items():
        values, names = y[inside], service[inside]
        spread = float(values.var())
        between = float(((pd.Series(values).groupby(names).transform("mean") - values.mean()) ** 2).mean())
        table_rows.append({"question": question, "when": "known at filing", "what": "the service itself", "_requests": int(inside.sum()), "explained_pct": 100.0 * between / spread})
        for when, what, group in recorded:
            table_rows.append({"question": question, "when": when, "what": f"inside a service: {what}", "_requests": int(inside.sum()), "explained_pct": 100.0 * beyond_chance(values, names, group[inside], rng)})
    explains = pd.DataFrame(table_rows)
    display(write(explains, folder, "what_explains"), view_of="fast_and_slow/what_explains.csv", title="WHAT GOES WITH A QUICK OR A LONG REQUEST: percent of the difference explained, beyond chance",
            float_format=lambda v: f"{v:.1f}")

    # all of it together, scored on requests held out at random
    import lightgbm as lgb
    index = np.flatnonzero(inside)
    facts = pd.DataFrame({"service": service, "neighborhood": neighborhood, "channel": text("channel"), "hour": hour + opened.dt.minute.to_numpy() / 60.0, "weekday": weekday, "holiday": features["is_holiday"].to_numpy()})
    later = facts.assign(date=(opened - opened.min()).dt.total_seconds().to_numpy() / 86400.0)
    after = later.assign(team=text("team_raw"), department=text("department_raw"))
    fold_of = rng.integers(0, CROSS, len(index))
    table_rows = []
    for question, y in questions.items():
        values, names = y[index], service[index]
        spread, left = float(values.var()), float(((values - pd.Series(values).groupby(names).transform("mean").to_numpy()) ** 2).mean())
        for label, table in (("the facts of the filing", facts), ("and the date, so what became of others filed then", later), ("and the team on record", after)):
            design = table.iloc[index].reset_index(drop=True)
            for column in design.columns:
                if not pd.api.types.is_numeric_dtype(design[column]):
                    design[column] = design[column].astype("category")
            guess = np.empty(len(index))
            for k in range(CROSS):
                train = fold_of != k
                params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=100, lambda_l2=5.0, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=1, num_threads=8)
                guess[~train] = lgb.train(params, lgb.Dataset(design[train], label=values[train]), num_boost_round=300).predict(design[~train])
            score = float(((guess - values) ** 2).mean())
            table_rows.append({"question": question, "what": label, "_requests": len(index), "explained_pct": 100.0 * (1 - score / spread), "explained_inside_a_service_pct": 100.0 * (1 - score / left)})
    predictable = pd.DataFrame(table_rows)
    display(write(predictable, folder, "predictable"), view_of="fast_and_slow/predictable.csv", title="ALL OF IT TOGETHER, on requests held out at random: an upper limit, and not a forecast", float_format=lambda v: f"{v:.1f}")

    # old requests: one by one, or many on one day?
    old = np.isin(service, named) & (state == CLOSED) & (time_days > MONTH)
    ended = (cases["opened_at_utc"] + pd.to_timedelta(np.where(np.isfinite(closed_after), closed_after, 0.0), unit="D")).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").to_numpy()
    per_day = pd.Series(together(service[old], ended[old])).value_counts()
    on_a_day = pd.Series(together(service[old], ended[old])).map(per_day).to_numpy()
    where = np.flatnonzero(old)
    table_rows = []
    for label, mask in (("on a day when 11 or more old requests of the service were closed", on_a_day >= small_groups.SMALL), ("on any other day", on_a_day < small_groups.SMALL)):
        part = where[mask]
        kinds = {"resolved": int((note[part] == "resolved").sum()), "noted": int((note[part] == "noted").sum()), "not_stated": int((~np.isin(note[part], ("resolved", "noted"))).sum())}
        table_rows.append({"closed": label, "requests": len(part), "_group": groups.add("clean_up_days", label, part), "_all": len(where), "share_of_old_closings": len(part) / len(where),
                           "service_days": int(len(set(together(service[part], ended[part])))), **safe_split(kinds, len(part))})
    clean = pd.DataFrame(table_rows)
    display(publish(clean, folder, "clean_up_days", groups, "requests"), view_of="fast_and_slow/clean_up_days.csv", title="REQUESTS CLOSED AFTER MORE THAN 30 DAYS: one by one, or many on one day?")

    # ================================================================ part 2: apart
    stored = stored_forecasts("e4_strategies", [SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[RELEASED].index.to_numpy()
    folds = make_folds()
    opened_ns = utc_ns(cases["opened_at_utc"])
    ended_ns = opened_ns + np.rint(time_days * DAY_NS).astype("int64") if rehearsal else utc_ns(cases["closed_at_utc"])
    names_all = sorted(set(service)); code = pd.Series(service).map({n: i for i, n in enumerate(names_all)}).to_numpy()
    areas = sorted(set(neighborhood)); area = pd.Series(neighborhood).map({n: i for i, n in enumerate(areas)}).to_numpy()
    slot = pd.Series(time_slot(features)).map({n: i for i, n in enumerate(TIME_SLOTS)}).to_numpy()
    S, K, A = len(names_all), len(TIME_SLOTS), len(areas)
    mornings = daily_cutoffs(opened.min(), folds[-1].test_end)
    utc = cutoffs_ns(mornings)
    at = pd.Index(mornings).get_indexer(information_cutoff(opened))                          # every request's morning: training rows get the forecast of their own day, as test rows do
    assert (at >= 0).all()
    replay = lambda cell, n: CountingReplay(opened_ns, time_days, state, cell, n_groups=n, ended_ns=ended_ns)
    of_service, of_slot, of_area = replay(code, S), replay(code * K + slot, S * K), replay(code * A + area, S * A)
    wide = lambda chances, n: tuple(np.repeat(part, n, axis=1) for part in chances)
    long_run = group_chances(of_service.counts(utc), SERVICE_PRIOR)
    recent = group_chances(of_service.counts(utc, RECENT_HALF_LIFE), RECENT_STRENGTH, toward=long_run)
    points = [EDGE[h] for h in HORIZONS]
    read = lambda chances, cell: curves(*chances)[at, cell][:, points]
    slot_curve = read(group_chances(of_slot.counts(utc), SLOT_PRIOR, toward=wide(long_run, K)), code * K + slot)
    slot_recent = read(group_chances(of_slot.counts(utc, RECENT_HALF_LIFE), RECENT_STRENGTH, toward=wide(recent, K)), code * K + slot)
    area_curve = read(group_chances(of_area.counts(utc), AREA_PRIOR, toward=wide(long_run, A)), code * A + area)
    as_stored = lambda name: np.vstack(stored[name]["cif"].to_numpy()).astype("float64")[:, points]
    released, trees = as_stored(RELEASED), as_stored(TREES)
    if not rehearsal:
        assert float(np.abs(slot_curve[rows] - as_stored(SLOT_CURVE)).max()) < 1e-6, "the replay does not reproduce the stored forecasts"

    def with_trees(curve: np.ndarray) -> np.ndarray:
        return (curve[rows] + trees) / 2.0

    forecasts = {
        "level by neighborhood, shape by time slot": with_trees(put_together(area_curve[:, -1], shape_of(slot_curve))),
        "level from the long run, shape from recent weeks": with_trees(put_together(slot_curve[:, -1], shape_of(slot_recent))),
        "level from recent weeks, shape from the long run": with_trees(put_together(slot_recent[:, -1], shape_of(slot_curve))),
    }

    # the trained parts: each begins at the counted curve of the request's own morning and learns what to change
    design = features.reset_index(drop=True).copy()
    categories = [c for c in design.columns if not pd.api.types.is_numeric_dtype(design[c])]
    for column in categories:
        design[column] = design[column].astype("category")
    for position, h in enumerate(HORIZONS):
        design[f"counted_{h}d"] = slot_curve[:, position]
    counted_shape = shape_of(slot_curve)
    known_at = lambda h, cutoff_ns: opened_ns + int(h) * DAY_NS <= cutoff_ns                 # the answer to "closed within h days" was known by then
    whole, shape = np.full((len(rows), len(HORIZONS)), np.nan), np.full((len(rows), len(HORIZONS)), np.nan)
    fold_name = stored[RELEASED]["fold"].astype(str).to_numpy()
    for fold in folds:
        cutoff = cutoff_to_utc(fold.train_cutoff).value
        ask_positions = np.flatnonzero(fold_name == fold.name)
        ask = rows[ask_positions]
        for position, h in enumerate(HORIZONS):
            train = np.flatnonzero(known_at(h, cutoff))
            y = (closed_after <= h).astype("float64")
            whole[ask_positions, position] = boosted(design, y, slot_curve[:, position], train, ask, categories)
            if h != MONTH:
                closers = np.flatnonzero(known_at(MONTH, cutoff) & (closed_after <= MONTH))   # only requests that were closed within 30 days, once that could be known
                shape[ask_positions, position] = boosted(design, y, counted_shape[:, position], closers, ask, categories)
        tell(f"  window {fold.name}: trained ({clock.time() - started:.0f}s)")
    shape[:, -1] = 1.0
    level = whole[:, -1]
    one_part, two_part = np.maximum.accumulate(whole, axis=1), put_together(level, shape)
    forecasts.update({"trained level, released shape": put_together(level, shape_of(released)), "released level, trained shape": put_together(released[:, -1], shape),
                      "trained level, trained shape": two_part, "released model and trained level and shape, averaged": (released + two_part) / 2.0})
    assert list(forecasts) == list(CANDIDATES)

    answered = request_status(prep)[rows] == "supported"
    seen, after_all = follow[rows], closed_after[rows]
    opened_rows = opened.iloc[rows].reset_index(drop=True)
    y = {h: np.where(seen >= h, (after_all <= h).astype("float64"), np.nan) for h in HORIZONS}
    gap = lambda forecast, h: (forecast[:, HORIZONS.index(h)] - y[h]) ** 2
    primary = lambda forecast: sum(gap(forecast, h) for h in PRIMARY) / len(PRIMARY)
    asked = {"primary metric (1, 3 and 7 days)": (primary, seen >= 7), "closed within 14 days": (lambda f: gap(f, 14), seen >= 14), "closed within 30 days": (lambda f: gap(f, 30), seen >= 30)}
    populations = {"all requests": np.ones(len(rows), dtype=bool), "answered requests": answered}

    def contests(pairs):
        out = []
        for population, who in populations.items():
            for question, (loss, old_enough) in asked.items():
                use = who & old_enough
                for label, a, against, b in pairs:
                    one, two = loss(a)[use], loss(b)[use]
                    d = paired(one, two, opened_rows[use])
                    out.append({"population": population, "question": question, "model": label, "compared_with": against, "_requests": int(use.sum()), "squared_error": float(one.mean()),
                                "difference_pct": 100.0 * d["difference"] / two.mean(), "low_pct": 100.0 * d["ci_low"] / two.mean(), "high_pct": 100.0 * d["ci_high"] / two.mean()})
        return pd.DataFrame(out)

    apart = contests([(label, forecast, "released model", released) for label, forecast in forecasts.items()])
    display(write(apart, folder, "apart"), view_of="fast_and_slow/apart.csv", title="APART: each way of putting level and shape together, against the released model (percent, negative is better)", float_format=lambda v: f"{v:.3f}")
    split = contests([("two parts: level and shape", two_part, "one part: each horizon by itself", one_part), ("one part: each horizon by itself", one_part, "released model", released)])
    display(write(split, folder, "split_or_not"), view_of="fast_and_slow/split_or_not.csv", title="THE SPLIT ITSELF: the same learner with the same inputs, with and without it", float_format=lambda v: f"{v:.3f}")

    left_over = groups.problems()
    if left_over:
        raise SmallGroupFound(f"{len(left_over)} small group(s) can be worked out by combining tables, the first: {left_over[0]}")
    if rehearsal:
        say(f"the rehearsal ran to the end in {clock.time() - started:.0f}s, on shuffled outcomes. Nothing is shown.")
        return 0
    met = apart[(apart["difference_pct"] <= -2.0) & (apart["high_pct"] < 0) & (apart["question"] != "closed within 14 days")]
    pick = lambda table, label, question: round(float(table[(table["population"] == "all requests") & (table["model"] == label) & (table["question"] == question)]["difference_pct"].iloc[0]), 3)
    record_run("fast_and_slow", snapshot, {"min_service": MIN_SERVICE, "rounds": ROUNDS, "learner": {k: v for k, v in LEARNER.items() if k != "num_threads"}, "candidates": list(CANDIDATES), "bar_pct": 2.0},
               {"services": len(named), "candidates_over_the_bar": sorted(set(met["model"])),
                "all_requests_pct": {label: {question: pick(apart, label, question) for question in asked} for label in forecasts}},
               clock.time() - started)
    say(f"\ncandidates at least 2% better than the released model: {', '.join(sorted(set(met['model']))) or 'none'}")
    say(f"tables in {folder.relative_to(ROOT).as_posix()}; {clock.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
