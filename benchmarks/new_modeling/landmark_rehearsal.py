"""L1. In-memory rehearsal on wholly invented assignments, copies and exits.

This is a controlled detector test. It cannot read a case file or evaluation
log, select a real cohort, change the collector or authorize a release.
Run from the worktree with python -B -m benchmarks.new_modeling.landmark_rehearsal
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import sys

import numpy as np
import pandas as pd

from benchmarks.new_modeling import lifecycle as lc

PLAN = "c8b7ffb402cda0855b438b9861a32fb08f4a29cc"
SEED = 20261224
N, TRAIN, TEST, DRAWS = 2000, 12, 8, 4000
START = pd.Timestamp("2024-01-08 08:30", tz=lc.ZONE)
WEEK = pd.Timedelta(hours=168)
SCENARIOS = ("null", "weak", "strong")
CHANGED, UNCHANGED, UNKNOWN, ABSENT = 1, 0, -1, -2
RESULTS = {"null": "stop", "weak": "stop", "strong": "detected"}


def require(ok):
    if not ok:
        raise ValueError("Invalid invented rehearsal")


def movement(copies, available_at):
    """Classify observed team movement at the last known status cutoff.

    A certain movement can survive an uninformative later observation.
    Continuing unchanged requires observed endpoints spanning the full week.
    Absence from the latest copy is never evidence that the case is open.
    """
    known = lc._available(copies, available_at, ("team",))
    end = lc._utc(known[-1].observed)
    left = end - WEEK
    observations = [lc._utc(c.observed) for c in known]
    keys = pd.Index(dict.fromkeys(key for c in known for key in c.cases.index), name="case_id")
    result = pd.Series(UNKNOWN, index=keys, dtype="int8")
    coverage = [i for i, t in enumerate(observations) if t <= left]
    if coverage:
        start = coverage[-1]
        sufficient = all(b-a < WEEK for a,b in zip(observations[start:], observations[start+1:]))
        if sufficient:
            levels = pd.concat([c.cases.team for c in known[start:]], axis=1).reindex(keys)
            stable = levels.notna().all(axis=1) & levels.ne("").all(axis=1) & levels.eq(levels.iloc[:,0], axis=0).all(axis=1)
            result.loc[stable] = UNCHANGED
    transitions = lc.changes(known, ("team",))
    for row in transitions[transitions.field.eq("team")].itertuples(index=False):
        first, last = lc._utc(row.after), lc._utc(row.by)
        require(first < last <= end and lc._utc(row.known_at) <= lc._utc(available_at))
        if first >= left and last - first < WEEK:
            result.at[row.case_id] = CHANGED
    result.loc[~result.index.isin(known[-1].cases.index)] = ABSENT
    return result


def labels(closure_hours, transfer_hours, unresolved):
    """Elapsed time from a confirmed open status. A prior competing exit wins."""
    closed, handed = (np.asarray(values, dtype=float) for values in (closure_hours, transfer_hours))
    missing = np.asarray(unresolved)
    require(closed.ndim == 1 and closed.shape == handed.shape == missing.shape and missing.dtype == bool)
    require((closed > 0).all() and (handed > 0).all() and not ((closed == handed) & np.isfinite(closed)).any())
    return np.where(missing, np.nan, ((closed <= 168) & (closed < handed)).astype(float))


@dataclass(frozen=True)
class Cohort:
    week: int
    status: pd.Timestamp
    received: pd.Timestamp
    keys: pd.Index = field(repr=False)
    group: np.ndarray = field(repr=False)
    movement: np.ndarray = field(repr=False)
    shuffled: np.ndarray = field(repr=False)


@dataclass(frozen=True)
class Followup:
    keys: pd.Index = field(repr=False)
    yt: np.ndarray = field(repr=False)
    available_ns: np.ndarray = field(repr=False)


def shuffle_movement(moves, group, rng):
    """Shuffle within each service, age and week, keeping missing positions fixed."""
    shuffled = moves.copy()
    for k in np.unique(group):
        eligible = (group == k) & (moves != UNKNOWN)
        shuffled[eligible] = rng.permutation(moves[eligible])
    return shuffled


def scenarios(name, s, a, w):
    require(name in SCENARIOS)
    if name == "null":
        probability = .1 + .2*s + .04*a + .02*w
        return .08 + .32*s + .04*a + .04*w, probability, probability
    return (.2, .16, .21 if name == "weak" else .36)


def weeks(name):
    """Assignments and observation clocks come from separate streams before drawing exits."""
    design, teams, gaps, exits, delays, shuffle, _ = [np.random.default_rng(seed)
        for seed in np.random.SeedSequence(SEED).spawn(7)]
    result = []
    for week in range(TRAIN + TEST):
        status = START + pd.DateOffset(weeks=week)
        received = status + pd.Timedelta(hours=3)
        keys = pd.Index([f"invented-{week}-{i}" for i in range(N)], name="case_id")
        service, older = design.integers(0, 2, size=(2, N))
        age = 14 + 7*older
        filed = status - pd.to_timedelta(age, unit="D")
        require(((status - filed) >= 14*lc.DAY).all())
        week_type = week % 2
        group = 4*service + 2*older + week_type
        chance, usual, moved = scenarios(name, service, older, week_type)
        assignment = teams.random(N) < chance
        unavailable = gaps.random(N) < .05
        history = []
        for back in range(8, -1, -1):
            observed = status - pd.DateOffset(days=back)
            value = np.where(assignment & (back <= 2), "new", "old")
            # The whole series is blank here to avoid manufacturing a
            # movement by comparing a missing string with an assignment.
            frame = pd.DataFrame({"team": np.where(unavailable, "", value)}, index=keys)
            history.append(lc.Copy(observed + pd.Timedelta(hours=1), frame,
                                   retrieved_at=observed + pd.Timedelta(hours=3), data_through=observed))
        seen = movement(history, received).reindex(keys).to_numpy()
        require(np.array_equal(seen, np.where(unavailable, UNKNOWN, assignment)))
        cohort = Cohort(week, status, received, keys, group, seen, shuffle_movement(seen, group, shuffle))
        success = exits.random(N) < np.where(assignment, moved, usual)
        handoff = ~success & (exits.random(N) < .3)
        when = 1. + 166.*exits.random(N)
        closed = np.where(success, when, np.where(handoff, 160., np.inf))
        handed = np.where(handoff, 24., np.inf)
        unresolved = gaps.random(N) < .005
        availability = (status + WEEK).value + ((6 + delays.random(N)*24) * 3600 * 1e9).astype("int64")
        result.append((cohort, Followup(keys, labels(closed, handed, unresolved), availability)))
    return result


def check_cohort(cohort):
    size = len(cohort.keys)
    require(type(cohort.week) is int and 0 <= cohort.week < TRAIN+TEST and size > 0
            and cohort.status == START + pd.DateOffset(weeks=cohort.week)
            and cohort.received == cohort.status+pd.Timedelta(hours=3)
            and cohort.keys.is_unique and all(str(k).startswith("invented-") for k in cohort.keys))
    require(all(a.shape == (size,) and a.dtype.kind in "iu" for a in
                (cohort.group, cohort.movement, cohort.shuffled)))
    require(np.isin(cohort.group, range(8)).all() and (cohort.group % 2 == cohort.week % 2).all())
    for m in (cohort.movement, cohort.shuffled):
        require(np.isin(m, [CHANGED, UNCHANGED, UNKNOWN]).all())
    require(np.array_equal(cohort.shuffled == UNKNOWN, cohort.movement == UNKNOWN))


def check_followup(cohort, data, *, before):
    require(data.keys.equals(cohort.keys) and data.yt.shape == data.available_ns.shape == (len(cohort.keys),)
            and data.yt.dtype.kind == "f" and data.available_ns.dtype.kind == "i"
            and (data.available_ns > (cohort.status+WEEK).value).all())
    received = data.available_ns < before.value
    known = data.yt[received]
    require((np.isin(known, [0., 1.]) | np.isnan(known)).all())
    return received


def forecast(earlier, current, *, shuffled=False):
    """A reference and challenger fitted only on genuinely mature, received follow-up."""
    check_cohort(current)
    seen = set(current.keys)
    totals = np.zeros(8)
    positive = np.zeros(8)
    counts = np.zeros(16)
    events = np.zeros(16)
    for group, outcome in earlier:
        check_cohort(group)
        require(group.week < current.week and group.status < current.status and seen.isdisjoint(group.keys))
        seen.update(group.keys)
        eligible = check_followup(group, outcome, before=current.received)
        eligible[eligible] = np.isfinite(outcome.yt[eligible])
        if not eligible.any():
            continue
        require(group.status + WEEK < current.received)
        cell = group.group[eligible]
        y = outcome.yt[eligible]
        move = (group.shuffled if shuffled else group.movement)[eligible]
        totals += np.bincount(cell, minlength=8)
        positive += np.bincount(cell, weights=y, minlength=8)
        present = move != UNKNOWN
        index = cell[present] * 2 + move[present]
        counts += np.bincount(index, minlength=16)
        events += np.bincount(index, weights=y[present], minlength=16)
    require((totals[current.group] > 0).all())
    baseline = (positive[current.group]+.5) / (totals[current.group]+1)
    feature = current.shuffled if shuffled else current.movement
    known = feature != UNKNOWN
    index = 2*current.group[known] + feature[known]
    adjusted = baseline.copy()
    adjusted[known] = (events[index] + 50*baseline[known]) / (counts[index]+50)
    return baseline, adjusted

def upper(candidate, baseline, truth, fraction):
    """Worst per-case margin against a target, using one common binary label."""
    require(candidate.shape == baseline.shape == truth.shape and len(truth) > 0 and truth.ndim == 1
            and candidate.dtype.kind == baseline.dtype.kind == truth.dtype.kind == "f"
            and 0 <= fraction < 1 and np.isin(truth[~np.isnan(truth)], [0., 1.]).all())
    require(all(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all() for p in (candidate, baseline)))
    zero = candidate**2 - (1-fraction)*baseline**2
    one = (1-candidate)**2 - (1-fraction)*(1-baseline)**2
    return np.where(np.isnan(truth), np.maximum(zero, one), np.where(truth == 1, one, zero))


def passes(points, fraction, picks):
    """A block is one or two intact status weeks. Resample paired sums and their masses."""
    require(len(points) == TEST)
    sizes, diff, margin = [], [], []
    for p, q, outcome in points:
        # No reason to interpret tiny simulated groups even internally.
        if (outcome == 1).sum() < 11 or (outcome == 0).sum() < 11:
            return False
        sizes.append(len(outcome))
        diff.append(np.sum(upper(p, q, outcome, 0.)))
        margin.append(np.sum(upper(p, q, outcome, fraction)))
    if sum(margin) > 0:
        return False
    require(set(picks) == {1, 2})
    for width, draw in picks.items():
        require(draw.shape == (DRAWS, TEST//width) and draw.dtype.kind in "iu"
                and (draw >= 0).all() and (draw < TEST//width).all())
        denominator = np.asarray(sizes).reshape(-1, width).sum(axis=1)
        numerator = np.asarray(diff).reshape(-1, width).sum(axis=1)
        paired = numerator[draw].sum(axis=1) / denominator[draw].sum(axis=1)
        if np.quantile(paired, .975) >= 0:
            return False
    return True


def compare(history, *, shuffled):
    """Do not expose any case scores, synthetic years or panel measurements."""
    require(len(history) == TRAIN + TEST and [row.week for row, _ in history] == list(range(TRAIN+TEST)))
    seen = set()
    for cohort, _ in history:
        check_cohort(cohort)
        # Check expected membership independently of both supplied panels.
        # An identical omission on both sides must still stop the test.
        expected = pd.Index([f"invented-{cohort.week}-{i}" for i in range(N)])
        require(cohort.keys.equals(expected))
        for cell in np.unique(cohort.group):
            mask = cohort.group == cell
            require(np.array_equal(np.sort(cohort.movement[mask]), np.sort(cohort.shuffled[mask])))
        require(seen.isdisjoint(cohort.keys))
        seen.update(cohort.keys)
    at = history[-1][0].status + pd.Timedelta(days=9)
    panels = {key: [] for key in ("all", "changes", "others")}
    for i in range(TRAIN, TRAIN+TEST):
        cohort, truth = history[i]
        base, challenger = forecast(history[:i], cohort, shuffled=shuffled)
        require(check_followup(cohort, truth, before=at).all())
        assignment = cohort.shuffled if shuffled else cohort.movement
        changed = assignment == CHANGED
        use = {"all": np.ones(len(base), dtype=bool), "changes": changed, "others": ~changed}
        for name, mask in use.items():
            panels[name].append((challenger[mask], base[mask], truth.yt[mask]))
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(7)[-1])
    draws = {w: rng.integers(0, TEST//w, size=(DRAWS, TEST//w)) for w in (1,2)}
    whole = passes(panels["all"], .02, draws)
    moved = passes(panels["changes"], .05, draws)
    rest = passes(panels["others"], 0., draws)
    return "detected" if whole or (moved and rest) else "stop"


def run():
    verdict = {}
    for name in SCENARIOS:
        history = weeks(name)
        result = compare(history, shuffled=False)
        negative = compare(history, shuffled=True)
        require(result == RESULTS[name] and negative == "stop")
        verdict[name] = result
    return {"scope": "invented_only", **verdict, "shuffled_controls": "stop", "real_study": "locked"}


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if args:
        print("The invented rehearsal accepts no arguments.")
        return 2
    try:
        verdict = run()
    except (Exception, SystemExit):
        print("Rehearsal stopped. Real data remain locked.")
        return 1
    print(json.dumps(verdict, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
