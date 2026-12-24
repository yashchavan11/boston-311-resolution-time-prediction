"""Does the City's target closing date help a forecast?

target_dates.py found what the target is: the opening time plus a number of days fixed by the service, set at filing and
almost never changed. So it cannot tell two requests of one service apart. Three uses are left, and this script tests them.
What would count as success was written down and committed before the first run.

1. THE CHANCE THAT THE TARGET IS MET
   "The City aims to close these within 3 days. About 9 in 10 are." The number is the released model's chance at the
   service's target.
   Compared with: what a page could say without a model, the share of the service's requests of the last eight weeks that
   were closed in that time. Also the service's own counting curve, and the target taken at its word (always met).
   Success: a lower squared error than the service's record, with an interval that excludes zero.
   As worded: the sentence is held to the rule of displayed_duration.py for a share in words (at least 200 requests in
   eight weeks, within 10 points), chosen at six dates and checked on the two weeks after each.

2. WHAT THE TARGET ADDS TO A FORECAST
   The target alone: at its word, and as a counting curve of all services that share a target, blind to the service.
   With the service: its own curve counted only on cases filed under its current target, so that a change of policy is
   noticed on the day it happens. And both of these inside the released model.
   Success: at least 2% better than the released model on the product's primary metric (the evaluation plan's bar for a
   different recipe).

3. A STARTING POINT FOR A SERVICE THE SYSTEM HAS BARELY SEEN
   A new service's target is known from its first request. Services with the same target may be better company than all
   services. Tested as in the earlier research (next_model/little_history.py): large services are made to look as if they
   had started 1, 3, 7, 14 or 28 days ago.
   Compared with the released starting point, and with the best one known so far, the all-services curve scaled to the
   service's own speed.
   Success: it recovers more of what full history would give than the scaled start does during the first two weeks, with an
   interval that excludes zero, and it does no harm on the real requests.

ADDED AFTER THE FIRST RUN (the three questions were committed at 168df43 and have not been changed)
   ``target_itself.csv``. Counting only the cases under the current target looked 4% better on services with little
   history, most of which have only ever had one target. So the target could not be the reason. That method also leans on the
   service's own cases twice, and so half as much on the all-services curve. The table sets each use of the target beside
   the same method without the target. The same holds in part for the start from the target: a service with an unusual
   target is pooled mostly with itself. So that one is also set beside the curve that leans half as much on all services.

A service's target on a given morning is the most common target among its requests of the four weeks before (or of all time
before, if it had none in those weeks). No request's own target is used: a resident asks before filing.

Tables in reports/new_modeling/target_forecasts/
------------------------------------------------
target_met.csv             question 1: squared error of each forecast of "closed by the target", by target
target_met_words.csv       question 1: the words against what happened
target_met_by_service.csv  question 1: the sentence for each answered service on 23 November 2026
target_met_later.csv       question 1: how often the sentence still held in the two weeks after it had passed its check
primary.csv                question 2 and the real requests of question 3: the product's primary metric, by population
by_horizon.csv             the same by horizon, all requests
target_itself.csv          (added) each use of the target against the same method without it
policy_change.csv          the three street-light services, whose target changed in April 2026: one event, so a description
made_young.csv             question 3: large services made to look new

Development requests only, eight two-week windows from 3 August to 22 November 2026. Exploratory.

Run:  python benchmarks/new_modeling/target_forecasts.py
      python benchmarks/new_modeling/target_forecasts.py --rehearse    outcomes shuffled within the week of filing, nothing shown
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
from b311.models import TIME_SLOTS, time_slot
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.new_modeling.common import (
    OUTPUTS, REFERENCE, RELEASED, REPORTS, SLOT_CURVE, TREES, SmallGroupFound, load_development, load_new_system, paired, record_run, request_status, rule as small_groups, say,
    show, snapshot_of, stored_forecasts, write,
)
from benchmarks.new_modeling.displayed_duration import DECLARED, FIRST_CHECK, HELD_BACK, HOLDS, OFF, TOO_FEW, tenths_said, weekly_verdict
from benchmarks.new_modeling.page_words import in_ten
from benchmarks.new_modeling.recoverable import Groups, publish, with_shares
from benchmarks.new_modeling.target_dates import new_system_requests
from benchmarks.next_model.little_history import made_new, pooled_by_group, window_counts
from benchmarks.next_model.tracking import DAY_NS, N_BINS, CountingReplay, Counts, curves, cutoffs_ns, group_chances, overall_chances, scaled_start, utc_ns

FOLDER = REPORTS / "target_forecasts"
EDGES = [float(e) for e in BIN_EDGES_DAYS]
PRIMARY, HORIZONS = (1, 3, 7), (1, 3, 7, 14, 30)
ON_THE_CURVE = (1, 2, 3, 14, 30)                   # targets, in days, that are points of the closing curve and inside the product's horizon
SERVICE_PRIOR, SLOT_PRIOR, TARGET_PRIOR, SCALE_EVIDENCE = 20.0, 50.0, 20.0, 5.0      # the first two are the release settings
LATELY_DAYS, RECORD_DAYS = 28, 56                  # a service's current target; a service's record
RECENT_HALF_LIFE, RECENT_STRENGTH = 28.0, 200.0    # the recency weighting that the earlier research found best, for the policy change
YOUNG_DAYS = (1, 3, 7, 14, 28)
MATURE_DAYS, MATURE_REQUESTS = 90, 500             # as in little_history.py
STREET_LIGHTS = ("Street Light Outage", "Street Light Knockdown", "Street Light Other")
NOT_A_NUMBER_OF_DAYS = ("Missing / Knocked Down Sign", "Building Maintenance Violations", "No Building Permit or Violation of Permit")   # working-day rules (target_dates.py)
AT_ITS_WORD, RECORD = "the target at its word", "the service's record, last eight weeks"
NAMES = {
    RELEASED: "released model", REFERENCE: "service's own curve", "target_alone": "curve of all services with that target", "word": AT_ITS_WORD, "record": RECORD,
    "same_target": "service's curve, current target only", "target_start": "service's curve, started from its target", "scaled_start": "service's curve, scaled start",
    "target_scaled": "service's curve, started from its target and scaled", "less_pull": "service's curve, leaning half as much on all services",
}
START_NAMES = {"knows_nothing": "all services, nothing else", "release_start": "released start", "scaled_start": "scaled start", "split_scaled": "scaled start, two speeds",
               "team_start": "target start", "team_scaled": "target start, scaled", "team_split_scaled": "target start, scaled, two speeds", "full_history": "full history"}


# ---------------------------------------------------------------------------
# The service's target, and its record
# ---------------------------------------------------------------------------

def current_group(group: np.ndarray, service: np.ndarray, opened_ns: np.ndarray, mornings_ns: np.ndarray, n_services: int, n_groups: int, days: float) -> np.ndarray:
    """The most common group (a target) of each service among its cases of the last ``days`` days, at each morning.

    A service without a case in those days keeps the most common group of all its earlier cases. -1 where it had none. ``group``
    is -1 for a case without a target, which does not vote. Returns an array of shape (mornings, services).
    """
    lately, ever = np.zeros((len(mornings_ns), n_services, n_groups)), np.zeros((len(mornings_ns), n_services, n_groups))
    since = mornings_ns - int(round(days * DAY_NS))
    frame = pd.DataFrame({"service": service, "group": group, "opened": opened_ns})
    for (s, g), part in frame[frame["group"] >= 0].groupby(["service", "group"]):
        times = np.sort(part["opened"].to_numpy())
        before = np.searchsorted(times, mornings_ns, side="left")
        ever[:, int(s), int(g)] = before
        lately[:, int(s), int(g)] = before - np.searchsorted(times, since, side="left")
    return np.where(lately.sum(axis=2) > 0, lately.argmax(axis=2), np.where(ever.sum(axis=2) > 0, ever.argmax(axis=2), -1))


def recent_record(opened_ns: np.ndarray, closed_within: np.ndarray, days: float, mornings_ns: np.ndarray, window_days: float):
    """Of one service's cases old enough by each morning and filed in the ``window_days`` before that: how many, and how many closed within ``days``.

    ``closed_within`` says for each case whether it closed within ``days`` of its filing. A case counts only once that many days
    have passed, so nothing is used that was not known on the morning.
    """
    order = np.argsort(opened_ns, kind="stable")
    times, hits = opened_ns[order], np.concatenate([[0], np.cumsum(np.asarray(closed_within, dtype="int64")[order])])
    upto = np.searchsorted(times, mornings_ns - int(round(days * DAY_NS)), side="right")
    since = np.searchsorted(times, mornings_ns - int(round((days + window_days) * DAY_NS)), side="right")
    return (upto - since).astype("float64"), (hits[upto] - hits[since]).astype("float64")


def at_its_word(target_days: np.ndarray, horizons: Sequence[float] = EDGES) -> np.ndarray:
    """The target believed: nothing is closed before it and everything by it. No target, no belief: never closed."""
    target = np.nan_to_num(np.asarray(target_days, dtype="float64"), nan=np.inf)
    return (np.asarray(horizons, dtype="float64")[None, :] >= target[:, None]).astype("float64")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehearse", action="store_true", help="shuffle the outcomes, write outside the repository, show nothing")
    rehearsal = parser.parse_args(argv).rehearse
    folder = OUTPUTS / "rehearsal" / "target_forecasts" if rehearsal else FOLDER
    tell = (lambda text: None) if rehearsal else say
    display = (lambda *args, **kwargs: None) if rehearsal else show

    started = clock.time()
    dev = load_development(log=lambda m: tell(m))
    snapshot = snapshot_of(dev)
    prep = load_new_system(dev, log=lambda m: None)
    stored = stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED], with_curves=True)
    rows = stored[RELEASED].index.to_numpy()
    cases = prep.cases
    opened = cases["opened_at"]
    assert opened.max() < FINAL_HOLDOUT_START
    folds = make_folds()

    time_days, state, follow = (prep.outcomes[c].to_numpy() for c in ("time_days", "state", "follow_up_days"))
    opened_ns, ended_ns = utc_ns(cases["opened_at_utc"]), utc_ns(cases["closed_at_utc"])
    if rehearsal:
        rng, order = np.random.default_rng(0), np.arange(len(cases))
        weeks = opened.dt.to_period("W").astype(str).reset_index(drop=True)
        for index in weeks.groupby(weeks).groups.values():
            order[np.asarray(index)] = rng.permutation(np.asarray(index))
        time_days, state = np.minimum(time_days[order], follow), state[order]
        ended_ns = opened_ns + np.rint(time_days * DAY_NS).astype("int64")

    # ---------------------------------------------------------------- counts at every morning, by service and target
    service = cases["service_raw"].astype("object").where(cases["service_raw"].notna(), "unknown")
    names = sorted(service.unique()); code = {name: i for i, name in enumerate(names)}
    service_code, S = service.map(code).to_numpy(), len(names)
    days = new_system_requests(prep)["target_days"]
    common_days = sorted(float(d) for d, n in days.value_counts().items() if n >= small_groups.SMALL)
    target = days.map({d: i for i, d in enumerate(common_days)}).fillna(-1).to_numpy().astype("int64")       # a rare target counts as none
    T, target_of = len(common_days), np.array(common_days + [np.nan])                                       # target_of[-1] is "no target"
    slot = pd.Series(time_slot(prep.features)).map({name: i for i, name in enumerate(TIME_SLOTS)}).to_numpy()
    K = len(TIME_SLOTS)

    mornings = daily_cutoffs(folds[0].train_cutoff, folds[-1].test_end)
    utc = cutoffs_ns(mornings)
    at_morning = pd.Index(mornings).get_indexer(information_cutoff(opened.iloc[rows]))
    assert (at_morning >= 0).all()
    replay = lambda cell, n: CountingReplay(opened_ns, time_days, state, cell, n_groups=n, ended_ns=ended_ns)
    by_target = replay(service_code * (T + 1) + np.where(target >= 0, target, T), S * (T + 1)).counts(utc)
    by_slot = replay(service_code * K + slot, S * K).counts(utc)
    parts = lambda counts: (counts.at_risk, counts.closed, counts.competing)
    split = [part.reshape(len(utc), S, T + 1, N_BINS) for part in parts(by_target)]
    of_service = Counts(*(part.sum(axis=2) for part in split))
    everyone = Counts(*(part.sum(axis=1, keepdims=True) for part in parts(of_service)))
    current = current_group(target, service_code, opened_ns, utc, S, T, LATELY_DAYS)                         # (mornings, services)
    under_current = Counts(*(np.where((current >= 0)[:, :, None], np.take_along_axis(part, np.maximum(current, 0)[:, :, None, None], axis=2)[:, :, 0, :], whole)
                             for part, whole in zip(split, parts(of_service))))

    # ---------------------------------------------------------------- closing chances per service under each idea
    overall = overall_chances(everyone)
    wide = (overall[0][:, None, :], overall[1][:, None, :])
    reference = group_chances(of_service, SERVICE_PRIOR)
    pools = pooled_by_group(of_service, current, T)                                                          # each target's services together
    pool_chances = group_chances(pools, TARGET_PRIOR, toward=wide)
    from_target = tuple(np.where((current >= 0)[:, :, None], np.take_along_axis(part, np.maximum(current, 0)[:, :, None], axis=1), base[:, None, :]) for part, base in zip(pool_chances, overall))
    ideas = {
        REFERENCE: reference, "target_alone": from_target, "same_target": group_chances(under_current, SERVICE_PRIOR, toward=reference),
        "target_start": group_chances(of_service, SERVICE_PRIOR, toward=from_target),
        "scaled_start": group_chances(of_service, SERVICE_PRIOR, toward=scaled_start(of_service, SCALE_EVIDENCE)),
        "target_scaled": group_chances(of_service, SERVICE_PRIOR, toward=scaled_start(of_service, SCALE_EVIDENCE, base=from_target)),
        "less_pull": group_chances(of_service, SERVICE_PRIOR, toward=reference),                             # the control for "same_target": the same double use of the service's cases, any target
    }
    as_stored = lambda name: np.vstack(stored[name]["cif"].to_numpy()).astype("float64")
    mine, at_slot = service_code[rows], service_code[rows] * K + slot[rows]
    counting = {name: curves(*chances)[at_morning, mine] for name, chances in ideas.items()}
    per_slot = lambda chances: tuple(np.repeat(part, K, axis=1) for part in chances)
    trees = as_stored(TREES)
    inside = {name: (curves(*group_chances(by_slot, SLOT_PRIOR, toward=per_slot(chances)))[at_morning, at_slot] + trees) / 2.0 for name, chances in ideas.items() if name != "target_alone"}
    released = as_stored(RELEASED)
    if not rehearsal:
        off = max(float(np.abs(counting[REFERENCE] - as_stored(REFERENCE)).max()), float(np.abs(inside[REFERENCE] - released).max()))
        assert off < 1e-6, "the replay does not reproduce the stored forecasts"
    target_now = target_of[current[at_morning, mine]]                                                        # the service's target in days on the request's morning
    counting["word"] = at_its_word(target_now)

    # ---------------------------------------------------------------- outcomes
    closed_after = np.where(state[rows] == CLOSED, time_days[rows], np.inf)
    watched, opened_rows = follow[rows], opened.iloc[rows].reset_index(drop=True)
    opened_utc = cases["opened_at_utc"].iloc[rows].reset_index(drop=True)
    of_rows, status = service.iloc[rows].reset_index(drop=True), request_status(prep)[rows]
    fold_of = stored[RELEASED]["fold"].astype(str).to_numpy()
    y = {h: np.where(watched >= h, (closed_after <= h).astype("float64"), np.nan) for h in HORIZONS}
    edge = {h: EDGES.index(float(h)) for h in HORIZONS + (2,)}
    groups = Groups(len(rows))

    # ================================================================ 1. the chance that the target is met
    answered = (status == "supported") & ~of_rows.isin(HELD_BACK).to_numpy() & (of_rows != "unknown").to_numpy()
    asked = answered & np.isin(target_now, ON_THE_CURVE) & ~of_rows.isin(NOT_A_NUMBER_OF_DAYS).to_numpy()
    point = np.array([EDGES.index(d) if d in ON_THE_CURVE else 0 for d in target_now])
    met = closed_after <= target_now
    known = asked & (watched >= target_now)
    chance = {name: forecast[np.arange(len(rows)), point] for name, forecast in ((RELEASED, released), (REFERENCE, counting[REFERENCE]), ("target_alone", counting["target_alone"]))}
    chance["word"] = np.ones(len(rows))
    record, all_closed_after = np.full(len(rows), np.nan), np.where(state == CLOSED, time_days, np.inf)
    for d in ON_THE_CURVE:
        n_all, k_all = np.zeros(len(utc)), np.zeros(len(utc))
        by_name = {}
        for s in np.unique(service_code):
            of_s = service_code == s
            by_name[s] = recent_record(opened_ns[of_s], all_closed_after[of_s] <= d, d, utc, RECORD_DAYS)
            n_all += by_name[s][0]; k_all += by_name[s][1]
        level = k_all / np.maximum(n_all, 1.0)
        here = np.flatnonzero(asked & (target_now == d))
        n, k = (np.array([by_name[s][i][m] for s, m in zip(mine[here], at_morning[here])]) for i in (0, 1))
        record[here] = (k + SERVICE_PRIOR * level[at_morning[here]]) / (n + SERVICE_PRIOR)                    # pulled toward all services like every other count
    chance["record"] = record

    table_rows = []
    for d in ("any",) + ON_THE_CURVE:
        part = known & ((target_now == d) if d != "any" else True)
        if part.sum() < small_groups.SMALL:
            continue
        group = groups.add("target_met", str(d), np.flatnonzero(part), {"met": met[part]})
        for name in (RELEASED, "record", REFERENCE, "target_alone", "word"):
            loss, base = (chance[name][part] - met[part]) ** 2, (chance["record"][part] - met[part]) ** 2
            row = {"target_days": str(d), "model": NAMES[name], "requests": int(part.sum()), "_group": group, "_closed_by_the_target": int(met[part].sum()),
                   "closed_by_the_target": float(met[part].mean()), "average_forecast": round(float(chance[name][part].mean()), 3), "squared_error": float(loss.mean())}
            if name != "record":
                d_ = paired(loss, base, opened_rows[part])
                row.update(against_the_record_pct=100.0 * d_["difference"] / float(base.mean()), low_pct=100.0 * d_["ci_low"] / float(base.mean()), high_pct=100.0 * d_["ci_high"] / float(base.mean()))
            table_rows.append(row)
    target_met = pd.DataFrame(table_rows)
    display(publish(target_met, folder, "target_met", groups, "requests", {"met": "closed_by_the_target"}), view_of="target_forecasts/target_met.csv",
            title="1. WILL IT BE CLOSED BY THE CITY'S TARGET? squared error, against the service's own record (answered requests)", float_format=lambda v: f"{v:.4f}")

    said, words = tenths_said(chance[RELEASED]), np.array([in_ten(float(p)) for p in chance[RELEASED]], dtype=object)
    settled = opened_utc + pd.to_timedelta(np.where(asked, target_now, 0.0), unit="D")

    def verdicts_at(moment: pd.Timestamp) -> Dict[str, str]:
        mask = asked & (settled <= moment).to_numpy() & (settled > moment - pd.Timedelta(days=DECLARED.window_days)).to_numpy()
        return {name: weekly_verdict(said[index], met[index], DECLARED) for name, index in pd.Series(np.flatnonzero(mask)).groupby(of_rows[mask].to_numpy()).apply(lambda v: v.to_numpy()).items()}

    checks, later = [fold for fold in folds if fold.name >= FIRST_CHECK], []
    held = np.full(len(rows), TOO_FEW, dtype=object)
    for fold in checks:
        verdicts = verdicts_at(cutoff_to_utc(fold.train_cutoff))
        window = asked & (fold_of == fold.name)
        held[window] = of_rows[window].map(lambda s: verdicts.get(s, TOO_FEW)).to_numpy()
        for name in sorted(set(of_rows[window & known])):
            index = np.flatnonzero(window & known & (of_rows == name).to_numpy())
            if verdicts.get(name) == HOLDS and len(index) >= 100:
                later.append(weekly_verdict(said[index], met[index], DECLARED.__class__(min_checked=100)))
    scale = ["very few"] + [in_ten(k / 10.0) for k in range(1, 10)] + ["almost all"]
    table_rows = []
    for text in scale:
        part = known & (fold_of >= FIRST_CHECK) & (held == HOLDS) & (words == text)
        if part.any():
            table_rows.append(with_shares({"worded": text, "requests": int(part.sum()), "_group": groups.add("target_met_words", text, np.flatnonzero(part), {"met": met[part]})},
                                          pd.DataFrame({"met": met[part]}), {"met": "closed_by_the_target"}, ["met"]))
    display(publish(pd.DataFrame(table_rows), folder, "target_met_words", groups, "requests", {"met": "closed_by_the_target"}, within=[]), view_of="target_forecasts/target_met_words.csv",
            title="'THE CITY AIMS FOR N DAYS. ABOUT M IN 10 ARE CLOSED BY THEN': the words against what happened, services that had passed the check")
    now = cutoff_to_utc(FINAL_HOLDOUT_START)
    verdicts_now = verdicts_at(now)
    latest = asked & (settled <= now).to_numpy() & (settled > now - pd.Timedelta(days=DECLARED.window_days)).to_numpy()
    table_rows = []
    for name in sorted(set(of_rows[latest])):
        index = np.flatnonzero(latest & (of_rows == name).to_numpy())
        table_rows.append({"service": name, "target_days": float(pd.Series(target_now[index]).mode().iloc[0]), "_requests": len(index), "said": round(float(said[index].mean()), 3),
                           "_met": int(met[index].sum()), "closed_by_the_target": float(met[index].mean()), "sentence": verdicts_now.get(name, TOO_FEW)})
    by_service = pd.DataFrame(table_rows).sort_values(["sentence", "_requests"], ascending=[True, False]).reset_index(drop=True)
    display(write(by_service, folder, "target_met_by_service"), view_of="target_forecasts/target_met_by_service.csv", title="THE SENTENCE FOR EACH ANSWERED SERVICE ON 23 NOVEMBER 2026")
    after = pd.DataFrame([{"in_the_two_weeks_after": label, "times": sum(v == what for v in later)} for label, what in (("still within 10 points", HOLDS), ("off by more", OFF))])
    display(write(after, folder, "target_met_later"), view_of="target_forecasts/target_met_later.csv", title="A SENTENCE THAT HAD PASSED ITS CHECK, IN THE TWO WEEKS AFTER (services with 100 or more requests, one count per service and window)")

    # ================================================================ 2. what the target adds, and the starting points on real requests
    age = np.nan_to_num(prep.features["svc_history_days"].to_numpy()[rows], nan=0.0)
    first_seen = {s: np.sort(opened_ns[service_code == s]) for s in range(S)}
    own_cases = np.array([np.searchsorted(first_seen[s], utc[m], side="left") for s, m in zip(mine, at_morning)])
    cohort = watched >= 7.0
    populations = {"all requests": cohort, "answered requests": cohort & (status == "supported"), "not answered": cohort & (status != "supported"),
                   "service under 30 days old": cohort & (age < 30), "under 100 cases of the service so far": cohort & (own_cases < 100)}
    loss = lambda forecast, h: (forecast[:, edge[h]] - y[h]) ** 2
    primary = lambda forecast: sum(loss(forecast, h) for h in PRIMARY) / len(PRIMARY)
    alone = {name: primary(counting[name]) for name in counting}
    blended = {name: primary(inside[name]) for name in inside}
    main_loss = primary(released)
    contests = ([(NAMES[name], alone[name], NAMES[REFERENCE], alone[REFERENCE]) for name in ("word", "target_alone", "same_target", "target_start", "scaled_start", "target_scaled")]
                + [("released model with: " + NAMES[name], blended[name], NAMES[RELEASED], main_loss) for name in ("same_target", "target_start", "scaled_start", "target_scaled")])
    table_rows = []
    for population, mask in populations.items():
        group = groups.add("primary", population, np.flatnonzero(mask))
        for label, a, against, b in [(NAMES[REFERENCE], alone[REFERENCE], None, None), (NAMES[RELEASED], main_loss, None, None)] + contests:
            row = {"population": population, "model": label, "requests": int(mask.sum()), "_group": group, "primary_brier": float(a[mask].mean())}
            if against is not None:
                d_ = paired(a[mask], b[mask], opened_rows[mask])
                level = float(b[mask].mean())
                row.update(compared_with=against, difference_pct=100.0 * d_["difference"] / level, low_pct=100.0 * d_["ci_low"] / level, high_pct=100.0 * d_["ci_high"] / level)
            table_rows.append(row)
    primary_table = pd.DataFrame(table_rows)
    written = publish(primary_table, folder, "primary", groups, "requests")
    display(written[written["compared_with"].notna()][["population", "model", "requests", "primary_brier", "difference_pct", "low_pct", "high_pct"]], view_of="target_forecasts/primary.csv",
            title="2. WHAT THE TARGET ADDS: change in the primary metric, percent, negative is better", float_format=lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:.2f}")

    table_rows = []
    for population, mask in populations.items():
        for idea, control in (("same_target", "less_pull"), ("target_start", REFERENCE), ("target_start", "less_pull"), ("target_scaled", "scaled_start")):
            for where, losses in (("counting alone", alone), ("inside the released model", blended)):
                d_, level = paired(losses[idea][mask], losses[control][mask], opened_rows[mask]), float(losses[control][mask].mean())
                table_rows.append({"population": population, "model": NAMES[idea], "compared_with": NAMES[control], "what": where, "_requests": int(mask.sum()),
                                   "difference_pct": 100.0 * d_["difference"] / level, "low_pct": 100.0 * d_["ci_low"] / level, "high_pct": 100.0 * d_["ci_high"] / level})
    itself = pd.DataFrame(table_rows)
    display(write(itself, folder, "target_itself"), view_of="target_forecasts/target_itself.csv", title="(ADDED) WHAT THE TARGET ITSELF ADDS: each use of it against the same method without it, percent",
            float_format=lambda v: f"{v:.2f}")

    table_rows = []
    for h in HORIZONS:
        use = watched >= h
        for label, a, against, b in ([(NAMES[n], counting[n], NAMES[REFERENCE], counting[REFERENCE]) for n in ("target_alone", "same_target", "target_start", "scaled_start")]
                                     + [("released model with: " + NAMES[n], inside[n], NAMES[RELEASED], released) for n in ("same_target", "target_start", "scaled_start")]):
            one, two = loss(a, h)[use], loss(b, h)[use]
            d_ = paired(one, two, opened_rows[use])
            table_rows.append({"model": label, "compared_with": against, "horizon_days": h, "_requests": int(use.sum()), "difference_pct": 100.0 * d_["difference"] / two.mean(),
                               "low_pct": 100.0 * d_["ci_low"] / two.mean(), "high_pct": 100.0 * d_["ci_high"] / two.mean()})
    display(write(pd.DataFrame(table_rows), folder, "by_horizon"), view_of="target_forecasts/by_horizon.csv", title="THE SAME BY HORIZON, all requests", float_format=lambda v: f"{v:.2f}")

    # ---------------------------------------------------------------- one change of policy
    recent = replay(service_code, S).counts(utc, RECENT_HALF_LIFE)
    counting["recent"] = curves(*group_chances(recent, RECENT_STRENGTH, toward=reference))[at_morning, mine]
    table_rows = []
    for name in STREET_LIGHTS:
        for h in HORIZONS:
            use = (of_rows == name).to_numpy() & (watched >= h)
            if use.sum() < 100:
                continue
            base = loss(counting[REFERENCE], h)[use]
            for key, label in (("same_target", NAMES["same_target"]), ("recent", "service's curve, recent weeks count more")):
                d_ = paired(loss(counting[key], h)[use], base, opened_rows[use])
                table_rows.append({"service": name, "horizon_days": h, "model": label, "_requests": int(use.sum()), "squared_error_of_the_service_curve": float(base.mean()),
                                   "difference_pct": 100.0 * d_["difference"] / base.mean(), "low_pct": 100.0 * d_["ci_low"] / base.mean(), "high_pct": 100.0 * d_["ci_high"] / base.mean()})
    policy = pd.DataFrame(table_rows)
    display(write(policy, folder, "policy_change"), view_of="target_forecasts/policy_change.csv", title="ONE CHANGE OF POLICY: three street-light services whose target changed in April 2026", float_format=lambda v: f"{v:.3f}")

    # ================================================================ 3. large services made to look new
    old_enough = age >= MATURE_DAYS
    scored = of_rows[cohort & old_enough].value_counts()
    mature = sorted(name for name, n in scored.items() if n >= MATURE_REQUESTS and name != "unknown")
    full = curves(*reference)
    gap = {}
    for level_days in YOUNG_DAYS:
        store = {method: np.full(len(rows), np.nan) for method in START_NAMES}
        for name in mature:
            s = code[name]
            of = np.flatnonzero(service_code == s); of = of[np.argsort(opened_ns[of], kind="stable")]
            visible = window_counts(opened_ns[of], time_days[of], state[of], ended_ns[of], utc, level_days)
            t = current[:, s]
            pool = tuple(np.where((t >= 0)[:, None], part[np.arange(len(utc)), np.maximum(t, 0)], every[:, 0]) for part, every in zip(parts(pools), parts(everyone)))
            made = made_new(visible, tuple(part[:, s] for part in parts(of_service)), everyone, pool)
            made["full_history"] = full[:, s, :]
            here = np.flatnonzero((mine == s) & old_enough & cohort)
            for method, curve in made.items():
                at = curve[at_morning[here]]
                store[method][here] = sum((at[:, edge[h]] - y[h][here]) ** 2 for h in PRIMARY) / len(PRIMARY)
        gap[level_days] = store
    use = cohort & old_enough & of_rows.isin(mature).to_numpy()
    table_rows = []
    for level_days, store in gap.items():
        floor, ceiling = float(store["knows_nothing"][use].mean()), float(store["full_history"][use].mean())
        for method, label in START_NAMES.items():
            score = float(store[method][use].mean())
            row = {"days_of_history": level_days, "start": label, "_requests": int(use.sum()), "services": len(mature), "primary_brier": score, "gain_of_full_history_recovered_pct": 100.0 * (floor - score) / (floor - ceiling)}
            for against, column in (("release_start", "against_the_released_start"), ("scaled_start", "against_the_scaled_start")):
                if method.startswith("team") or (method == "scaled_start" and against == "release_start"):
                    d_, base = paired(store[method][use], store[against][use], opened_rows[use]), float(store[against][use].mean())
                    row.update({f"{column}_pct": 100.0 * d_["difference"] / base, f"{column}_low": 100.0 * d_["ci_low"] / base, f"{column}_high": 100.0 * d_["ci_high"] / base})
            table_rows.append(row)
    young = pd.DataFrame(table_rows)
    written = write(young, folder, "made_young")
    display(written.pivot_table(index="start", columns="days_of_history", values="gain_of_full_history_recovered_pct", sort=False).reset_index(), view_of="target_forecasts/made_young.csv",
            title=f"3. {len(mature)} LARGE SERVICES MADE TO LOOK NEW: percent of the gain of full history recovered, by days of history", float_format=lambda v: f"{v:.1f}")
    display(written[written["start"].str.startswith("target")][["days_of_history", "start", "against_the_released_start_pct", "against_the_scaled_start_pct", "against_the_scaled_start_low", "against_the_scaled_start_high"]],
            view_of="target_forecasts/made_young.csv", title="THE TARGET START AGAINST THE TWO KNOWN ONES (percent, negative is better)", float_format=lambda v: f"{v:.2f}")

    left_over = groups.problems()
    if left_over:
        raise SmallGroupFound(f"{len(left_over)} small group(s) can be worked out by combining tables, the first: {left_over[0]}")
    if rehearsal:
        say(f"the rehearsal ran to the end in {clock.time() - started:.0f}s, on shuffled outcomes. Nothing is shown.")
        return 0

    pick = lambda table, column, **where: round(float(table[np.logical_and.reduce([table[k] == v for k, v in where.items()])][column].iloc[0]), 3)
    record_run("target_forecasts", snapshot, {"service_prior": SERVICE_PRIOR, "slot_prior": SLOT_PRIOR, "target_prior": TARGET_PRIOR, "scale_evidence": SCALE_EVIDENCE, "current_target_days": LATELY_DAYS,
                                              "record_days": RECORD_DAYS, "young_days": list(YOUNG_DAYS), "mature_services": mature},
               {"target_met_requests": int(known.sum()), "released_against_the_record_pct": pick(target_met, "against_the_record_pct", target_days="any", model=NAMES[RELEASED]),
                "sentence_still_held": sum(v == HOLDS for v in later), "sentence_later_checks": len(later),
                "all_requests_pct": {label: pick(primary_table, "difference_pct", population="all requests", model=label) for label, _, against, _ in contests},
                "made_young_recovered_pct": {str(d): {label: pick(young, "gain_of_full_history_recovered_pct", days_of_history=d, start=label) for label in START_NAMES.values()} for d in YOUNG_DAYS}},
               clock.time() - started)
    say(f"\ntables in {folder.relative_to(ROOT).as_posix()}; {clock.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
