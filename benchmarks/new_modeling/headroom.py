"""How much better could any forecast be with what the City's file holds?

The studies before this one changed one thing at a time and gained almost nothing. This one asks how much there is to gain at all, on
the requests the released model is scored on and in the product's own metric.

A LIMIT, AND NOT A FORECAST
    A trained model is given the released model's own chances and, step by step, more facts. It is scored on requests held out at random,
    so it may learn from requests filed after the one it is scored on, and on the same day. No forecast can do that. What it gains over
    the released model is about the most that such facts could be worth. (About: a stronger learner or more requests could find a little
    more. The limit is measured with the project's usual learner and settings.)
        what is known at filing     service, neighborhood, how it was reported, hour, weekday, holiday
        and the day                 the date as well, so that it can see how other requests filed that day fared
        and the team on record      known only afterwards

A CANDIDATE
    The same model, trained only on earlier windows: a correction on top of the released model, learned from its past errors. This one is
    a forecast. The bar is the usual one, committed before the first run: at least 2% better than the released model on the primary metric,
    on all or on answered requests, with an interval that excludes zero.

Tables in reports/new_modeling/headroom/
    limit.csv        the released model, the simple methods and the limits, on the same requests
    candidate.csv    the correction learned from the past

Development requests of the eight two-week windows from 3 August to 22 November 2026 whose 7-day answer is known. Exploratory.

Run:  python benchmarks/new_modeling/headroom.py [--rehearse]
"""
import argparse
import sys
import time as clock
from pathlib import Path
from typing import Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.asof import cutoff_to_utc
from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.target import CLOSED
from benchmarks.new_modeling.common import (
    OUTPUTS, REFERENCE, RELEASED, REPORTS, SLOT_CURVE, load_development, load_new_system, paired, record_run, request_status, say, show, snapshot_of, stored_forecasts, write,
)
from benchmarks.new_modeling.displayed_duration import FIRST_CHECK
from benchmarks.new_modeling.fast_and_slow import boosted

FOLDER = REPORTS / "headroom"
PRIMARY, PARTS, REPEATS = (1, 3, 7), 10, 2
FACTS = ("service", "neighborhood", "channel", "hour", "weekday", "holiday")
STEPS = {"with what is known at filing": FACTS, "and the day, so how others filed then fared": FACTS + ("date",), "and the team on record, known only afterwards": FACTS + ("date", "team")}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehearse", action="store_true", help="shuffle the outcomes, write outside the repository, show nothing")
    rehearsal = parser.parse_args(argv).rehearse
    folder = OUTPUTS / "rehearsal" / "headroom" if rehearsal else FOLDER
    display = (lambda *args, **kwargs: None) if rehearsal else show

    started = clock.time()
    dev = load_development(log=lambda m: None if rehearsal else say(m))
    snapshot = snapshot_of(dev)
    prep = load_new_system(dev, log=lambda m: None)
    stored = stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, RELEASED])
    rows = stored[RELEASED].index.to_numpy()
    cases, outcomes = prep.cases.iloc[rows].reset_index(drop=True), prep.outcomes.iloc[rows].reset_index(drop=True)
    assert cases["opened_at"].max() < FINAL_HOLDOUT_START
    closed_after, watched = np.where(outcomes["state"] == CLOSED, outcomes["time_days"], np.inf), outcomes["follow_up_days"].to_numpy()
    if rehearsal:
        rng, order = np.random.default_rng(0), np.arange(len(cases))
        weeks = cases["opened_at"].dt.to_period("W").astype(str)
        for index in weeks.groupby(weeks).groups.values():
            order[np.asarray(index)] = rng.permutation(np.asarray(index))
        closed_after = closed_after[order]
    use = np.flatnonzero(watched >= 7.0)
    y = np.column_stack([(closed_after <= h).astype("float64") for h in PRIMARY])
    chance = {name: stored[name][[f"closed_within_{h}d" for h in PRIMARY]].to_numpy(dtype="float64") for name in stored}
    text = lambda column: cases[column].astype("object").where(cases[column].notna(), "unknown").astype(str).astype("category")
    opened = cases["opened_at"]
    design = pd.DataFrame({"service": text("service_raw"), "neighborhood": text("neighborhood"), "channel": text("channel"), "hour": opened.dt.hour + opened.dt.minute / 60.0, "weekday": opened.dt.dayofweek,
                           "holiday": prep.features["is_holiday"].to_numpy()[rows], "date": (opened - opened.min()).dt.total_seconds() / 86400.0, "team": text("team_raw")})
    for i, h in enumerate(PRIMARY):
        design[f"released_{h}d"] = chance[RELEASED][:, i]
    said = [f"released_{h}d" for h in PRIMARY]
    kinds = [c for c in design.columns if str(design[c].dtype) == "category"]

    # ---------------------------------------------------------------- the limit: requests held out at random
    rng, limits = np.random.default_rng(20261224), {}
    for label, columns in STEPS.items():
        wanted = list(columns) + said
        guess = np.zeros((len(cases), len(PRIMARY)))
        for repeat in range(REPEATS):
            part = rng.integers(0, PARTS, len(cases))
            for k in range(PARTS):
                train, ask = use[part[use] != k], use[part[use] == k]
                for i in range(len(PRIMARY)):
                    guess[ask, i] += boosted(design[wanted], y[:, i], chance[RELEASED][:, i], train, ask, [c for c in wanted if c in kinds], seed=repeat) / REPEATS
        limits[label] = guess

    # ---------------------------------------------------------------- the candidate: trained on earlier windows only
    fold_of, wanted = stored[RELEASED]["fold"].astype(str).to_numpy(), list(FACTS) + said
    corrected = chance[RELEASED].copy()
    for fold in [f for f in make_folds() if f.name >= FIRST_CHECK]:
        cutoff = cutoff_to_utc(fold.train_cutoff)
        ask = np.flatnonzero(fold_of == fold.name)
        for i, h in enumerate(PRIMARY):
            train = np.flatnonzero((cases["opened_at_utc"] + pd.Timedelta(days=h) <= cutoff).to_numpy() & (fold_of < fold.name))
            corrected[ask, i] = boosted(design[wanted], y[:, i], chance[RELEASED][:, i], train, ask, [c for c in wanted if c in kinds])
    error = lambda p: ((p - y) ** 2).mean(axis=1)
    base, answered = error(chance[RELEASED]), request_status(prep)[rows] == "supported"
    known, later = watched >= 7.0, (watched >= 7.0) & (fold_of >= FIRST_CHECK)

    def table(entries, scope):
        out = []
        for population, mask in (("all requests", scope), ("answered requests", scope & answered)):
            spread = float((y[mask] * (1 - y[mask].mean(axis=0)) ** 2 + (1 - y[mask]) * y[mask].mean(axis=0) ** 2).mean())
            for label, p in entries:
                e = error(p)
                d, level = paired(e[mask], base[mask], opened[mask]), float(base[mask].mean())
                out.append({"population": population, "model": label, "_requests": int(mask.sum()), "squared_error": float(e[mask].mean()), "explained_pct": 100.0 * (1 - float(e[mask].mean()) / spread),
                            "against_the_released_model_pct": 100.0 * d["difference"] / level, "low_pct": 100.0 * d["ci_low"] / level, "high_pct": 100.0 * d["ci_high"] / level})
        return pd.DataFrame(out)

    limit = table([("service's own curve", chance[REFERENCE]), ("time-slot curve, the strongest simple method", chance[SLOT_CURVE]), ("released model", chance[RELEASED])]
                  + [(f"limit: {label}", p) for label, p in limits.items()], known)
    display(write(limit, folder, "limit"), view_of="headroom/limit.csv", title="HOW MUCH THERE IS TO GAIN (limits are not forecasts: they are scored on requests held out at random)", float_format=lambda v: f"{v:.3f}")
    candidate = table([("released model, corrected by what it got wrong before", corrected)], later)
    display(write(candidate, folder, "candidate"), view_of="headroom/candidate.csv", title="A CORRECTION LEARNED FROM THE PAST, on the six later windows", float_format=lambda v: f"{v:.3f}")
    if rehearsal:
        say(f"the rehearsal ran to the end in {clock.time() - started:.0f}s, on shuffled outcomes. Nothing is shown.")
        return 0
    pick = lambda t, model: {p: round(float(v), 2) for p, v in t[t["model"] == model].set_index("population")["against_the_released_model_pct"].items()}
    record_run("headroom", snapshot, {"parts": PARTS, "repeats": REPEATS, "bar_pct": 2.0}, {"against_the_released_model_pct": {m: pick(limit, m) for m in limit["model"].unique() if m != "released model"},
                                                                                         "candidate_pct": pick(candidate, candidate["model"].iloc[0])}, clock.time() - started)
    say(f"\ntables in {folder.relative_to(ROOT).as_posix()}; {clock.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
