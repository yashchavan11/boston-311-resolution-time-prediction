"""Does the clock matter after a reopening or transfer? Synthetic research only.

All times are hours on an invented UTC timeline. Each family is an array
position shared by an original request and its visits. The benchmark accepts
no inputs from disk, writes no files and makes no calls to outside services.
"""
from __future__ import annotations

from dataclasses import dataclass
import sys

import numpy as np


DAY = 24
HORIZONS = (DAY, 3 * DAY, 7 * DAY)
WEEK = HORIZONS[-1]
SERVICES = 4
BINS = 8
SEED = 31106
FIRST_VISIT_DAY = 60
CALIBRATION = 28 * DAY
BLOCK = 14 * DAY
FIRST_TEST = (FIRST_VISIT_DAY + 112) * DAY
STARTS = tuple(FIRST_TEST + i * BLOCK for i in range(6))
END = STARTS[-1] + BLOCK
FINAL_READ = END + 9 * DAY
SCENARIOS = ("fresh", "persistent", "memoryless")
METHODS = ("Service and episode type", "Age from original filing", "Age from episode start",
           "Age since confirmation", "Prior wait", "Episode age and prior wait")


def require(ok):
    if not ok:
        raise ValueError("Invalid synthetic episode experiment")


@dataclass(frozen=True, slots=True)
class Link:
    parent: int
    child: int
    received: int


@dataclass(frozen=True, slots=True)
class Visit:
    family: int
    record: int
    service: int
    filed: int
    prior_exit: int
    prior_kind: str
    prior_seen: int
    start: int
    kind: str
    start_seen: int
    ask: int
    open_as_of: int | None


@dataclass(frozen=True)
class Features:
    """The learner receives no case positions, eventual exit or observation limit."""
    service: np.ndarray
    successor: np.ndarray
    filing_age: np.ndarray
    episode_age: np.ndarray
    confirmed_age: np.ndarray
    prior_wait: np.ndarray


@dataclass(frozen=True)
class Followup:
    exit_time: np.ndarray
    cause: np.ndarray
    observed_through: np.ndarray
    receipt_lag: np.ndarray


@dataclass(frozen=True)
class Panel:
    features: Features
    family: np.ndarray
    ask: np.ndarray
    followup: Followup
    scheduled: int
    open_checks: int


def _index(value):
    return (type(value) is int or isinstance(value, np.integer)) and value >= 0


def admissible(visits, links):
    """Require an open observation now and an unambiguous transition known earlier.

    An explicitly linked successor may have been entered before its parent was
    marked transferred. A later citation cannot be used to backdate a forecast.
    """
    visits, links = tuple(visits), tuple(links)
    require(all(_index(v.family) and _index(v.ask) for v in visits))
    require(all(_index(e.parent) and _index(e.child) and _index(e.received) for e in links))
    outgoing, incoming, first = {}, {}, {}
    edges = iter(sorted(links, key=lambda e: e.received))
    edge = next(edges, None)
    seen = set()
    accepted = []
    for visit in sorted(visits, key=lambda v: v.ask):
        while edge is not None and edge.received < visit.ask:
            outgoing.setdefault(edge.parent, set()).add(edge.child)
            incoming.setdefault(edge.child, set()).add(edge.parent)
            first.setdefault((edge.parent, edge.child), edge.received)
            edge = next(edges, None)

        v = visit
        require((v.family, v.ask) not in seen)
        seen.add((v.family, v.ask))
        if not all(_index(value) for value in (v.record, v.service, v.filed, v.prior_exit, v.prior_seen,
                                                v.start, v.start_seen, v.open_as_of)):
            continue
        if not (v.open_as_of == v.ask and v.filed < v.prior_exit <= v.prior_seen < v.ask
                and v.filed < v.start <= v.start_seen < v.ask and 0 <= v.service < SERVICES):
            continue
        confirmed = max(v.prior_seen, v.start_seen)
        if v.kind == "reopened":
            if (v.prior_kind != "closed" or v.record != v.family or v.prior_exit >= v.start
                    or v.family in outgoing or v.family in incoming):
                continue
        elif v.kind == "successor":
            if (v.prior_kind != "transferred" or v.record == v.family
                    or outgoing.get(v.family) != {v.record} or incoming.get(v.record) != {v.family}
                    or v.record in outgoing or v.family in incoming):
                continue
            if first[v.family, v.record] < confirmed:
                continue
            confirmed = first[v.family, v.record]
        else:
            continue
        accepted.append((v, confirmed))
    return accepted


def assemble(visits, links, outcomes):
    visits = tuple(visits)
    pairs = admissible(visits, links)
    require(pairs)
    known, confirmed = zip(*pairs)
    family = np.array([v.family for v in known], dtype=np.int64)
    ask = np.array([v.ask for v in known], dtype=np.int64)
    require(family.min() >= 0 and all(x.ndim == 1 and family.max() < len(x) for x in vars(outcomes).values()))
    require(len({len(x) for x in vars(outcomes).values()}) == 1)
    features = Features(
        np.array([v.service for v in known], dtype=np.int64),
        np.array([v.kind == "successor" for v in known], dtype=np.int64),
        np.array([v.ask - v.filed for v in known]),
        np.array([v.ask - v.start for v in known]),
        ask - np.asarray(confirmed),
        np.array([v.prior_exit - v.filed for v in known]),
    )
    planned = [v for v in visits if FIRST_TEST <= v.ask < END]
    return Panel(features, family, ask, outcomes, len(planned), sum(v.open_as_of == v.ask for v in planned))


def generate(scenario, *, seed=SEED, daily=72):
    """Simulate individual trajectories before any fitting or score calculation."""
    require(scenario in SCENARIOS and type(daily) is int and 1 <= daily <= 256)
    rng = np.random.default_rng(seed)
    days = np.repeat(np.arange(FIRST_VISIT_DAY, END // DAY), daily)
    n = len(days)
    ask = days * DAY + 9
    service = rng.integers(0, SERVICES, size=n)
    successor = rng.random(n) < .5
    # Some handoffs are recorded later than their successor's opening.
    start = ask - rng.integers(2, 121, size=n)
    prior_exit = start + np.where(successor, rng.integers(-4, 5, size=n), -rng.integers(6, 97, size=n))
    prior_wait = rng.integers(12, 21 * DAY, size=n)
    filed = prior_exit - prior_wait
    prior_seen = prior_exit + rng.integers(0, 4, size=n)
    start_seen = start + rng.integers(0, 4, size=n)
    linked = np.maximum(prior_seen, start_seen) + rng.integers(0, 12, size=n)
    evidence = rng.random(n)

    # Two independent exit clocks race. A mixture of faster and slower
    # subgroups changes the composition of the still-open population with age.
    chance_fast = np.full(n, .72)
    if scenario == "persistent":
        chance_fast = np.where(prior_wait < 10 * DAY, .92, .24)
    fast = rng.random(n) < chance_fast
    scale = (1. + .25 * service) * np.where(successor, 1.25, 1.)
    hours = 78. if scenario == "memoryless" else np.where(fast, 22., 350.)
    close = np.maximum(1, np.ceil(rng.exponential(scale * hours)).astype(np.int64))
    compete = np.maximum(1, np.ceil(rng.exponential(320., size=n)).astype(np.int64))
    other = np.where(rng.random(n) < .5, "transferred", "administrative")
    # The competing exit wins ties at the resolution of this artificial clock.
    cause = np.where(close < compete, "closed", other)
    end = start + np.minimum(close, compete)
    through = np.where(rng.random(n) < .10, ask + rng.integers(0, WEEK, size=n), FINAL_READ)
    outcomes = Followup(end, cause, through, rng.integers(0, 25, size=n))

    visits, links = [], []
    for i in range(n):
        child = i + n if successor[i] else i
        if successor[i] and evidence[i] >= .08:
            links.append(Link(i, child, linked[i]))
            if evidence[i] < .16:
                # A second destination or a second parent makes this handoff ambiguous.
                extra = Link(i, child + n, linked[i]) if i % 2 else Link(i + 3*n, child, linked[i])
                links.append(extra)
        # Keep both scheduled visits on one day so no fold boundary separates them.
        for when in (ask[i], ask[i] + 8):
            current = when if when < end[i] and when <= through[i] else None
            visits.append(Visit(i, child, service[i], filed[i], prior_exit[i],
                                "transferred" if successor[i] else "closed", prior_seen[i], start[i],
                                "successor" if successor[i] else "reopened", start_seen[i], when, current))
    return assemble(visits, links, outcomes)


def labels_at(panel, rows, cutoff):
    """Use a common mature cohort, including for early events.

    Each visit requires uninterrupted observation through day seven and
    receipt strictly before cutoff. An incomplete record contributes no label.
    """
    case = panel.family[rows]
    at = panel.ask[rows]
    follow = panel.followup
    lag = follow.receipt_lag[case]
    require((lag >= 0).all())
    mature = (at + WEEK <= follow.observed_through[case]) & (at + WEEK + lag < cutoff)
    rows, case, at = rows[mature], case[mature], at[mature]
    end = follow.exit_time[case]
    require((end > at).all())
    inside = end <= at + WEEK
    cause = follow.cause[case[inside]]
    require(np.isin(cause, ("closed", "transferred", "administrative")).all())
    labels = np.zeros((len(rows), len(HORIZONS)))
    labels[inside] = (cause[:, None] == "closed") & (end[inside, None] <= at[inside, None] + np.array(HORIZONS))
    return rows, labels


def _rates(groups, size, train, labels, query, parent, strength):
    """Each child borrows the same amount from its parent at every deadline."""
    require(groups.dtype.kind in "iu" and np.all((0 <= groups) & (groups < size)))
    cell = groups[train]
    total = np.bincount(cell, minlength=size)
    hits = np.column_stack([np.bincount(cell, weights=y, minlength=size) for y in labels.T])
    wanted = groups[query]
    return (hits[wanted] + strength * parent) / (total[wanted, None] + strength)


def age_groups(age, train):
    """Put comparable resolution on both clocks using training history alone."""
    edges = np.quantile(age[train], np.arange(1, BINS)/BINS, method="higher")
    return np.searchsorted(edges, age, side="right")


def calibrate(base, detailed, labels):
    """Minimize average Brier loss along the segment from base to detailed."""
    require(base.shape == detailed.shape == labels.shape and len(base) > 0)
    change = detailed - base
    mass = np.sum(change**2)
    if mass == 0:
        return 0.
    return float(np.clip(np.sum((labels-base) * change)/mass, 0., 1.))


def fit(x, train, target, cal, held, query):
    """Fit on earlier complete visits. Calibrate each refinement in a later window."""
    require(len(train) and len(cal) and len(query))
    n = len(train) + len(cal) + len(query)
    require(all(v.shape == (n,) and v.dtype.kind in "iu" for v in vars(x).values()))
    require(np.array_equal(np.concatenate((train, cal, query)), np.arange(n)))
    require(np.isin(x.successor, (0, 1)).all() and (x.prior_wait > 0).all())
    require((x.filing_age > x.prior_wait).all() and (x.filing_age > x.episode_age).all())
    require((x.episode_age >= x.confirmed_age).all() and (x.confirmed_age > 0).all())
    require(target.shape == (len(train), 3) and held.shape == (len(cal), 3))
    require(all(np.isin(y, (0., 1.)).all() and (np.diff(y, axis=1) >= 0).all() for y in (target, held)))
    asked = np.concatenate((cal, query))
    global_rate = (target.sum(axis=0) + 1) / (len(target) + 2)
    service = _rates(x.service, SERVICES, train, target, asked, global_rate, 48.)
    classes = 2 * x.service + x.successor
    size = 2 * SERVICES
    base = _rates(classes, size, train, target, asked, service, 32.)
    bins = [age_groups(age, train) for age in (x.filing_age, x.episode_age, x.confirmed_age, x.prior_wait)]
    rates = [_rates(classes * BINS + codes, size * BINS, train, target, asked, base, 24.) for codes in bins]
    joint = (classes * BINS + bins[1]) * BINS + bins[3]
    rates.append(_rates(joint, size * BINS**2, train, target, asked, rates[1], 16.))

    estimates, weights = [base[len(cal):]], []
    for detail in rates:
        weight = calibrate(base[:len(cal)], detail[:len(cal)], held)
        weights.append(weight)
        estimates.append((1.-weight) * estimates[0] + weight * detail[len(cal):])
    forecasts = np.stack(estimates, axis=1)
    require(forecasts.shape == (len(query), len(METHODS), len(HORIZONS)))
    require(np.all((0 <= forecasts) & (forecasts <= 1)) and (np.diff(forecasts, axis=2) >= -1.e-12).all())
    return forecasts, np.array(weights)


@dataclass(frozen=True)
class Forecast:
    rows: np.ndarray
    probabilities: np.ndarray
    weights: np.ndarray


def issue(panel, start):
    """Expanding fit, rolling calibration, then an untouched fortnight."""
    require(start in STARTS)
    freeze = start - CALIBRATION
    at = panel.ask
    train, target = labels_at(panel, np.flatnonzero(at < freeze), freeze)
    cal, held = labels_at(panel, np.flatnonzero((at >= freeze) & (at < start)), start)
    query = np.flatnonzero((at >= start) & (at < start+BLOCK))
    families = [panel.family[rows] for rows in (train, cal, query)]
    for i in range(len(families)):
        for earlier in families[:i]:
            require(not np.intersect1d(families[i], earlier).size)
    # Pass only the three eligible sets, without family positions or future observations.
    selected = np.concatenate((train, cal, query))
    x = Features(*(values[selected] for values in vars(panel.features).values()))
    a, b = len(train), len(train) + len(cal)
    probabilities, weights = fit(x, np.arange(a), target, np.arange(a, b), held, np.arange(b, len(selected)))
    return Forecast(query, probabilities, weights)


@dataclass(frozen=True)
class Summary:
    scheduled: int
    open_checks: int
    issued: int
    scored: int
    mean: np.ndarray
    per_family: np.ndarray
    by_block: np.ndarray
    by_episode: np.ndarray
    calibration: np.ndarray


def evaluate(panel):
    """Score every eligible validation visit that has complete follow-up."""
    batches = [issue(panel, t) for t in STARTS]
    rows = np.concatenate([block.rows for block in batches])
    predictions = np.concatenate([block.probabilities for block in batches])
    expected = np.flatnonzero((panel.ask >= FIRST_TEST) & (panel.ask < END))
    require(np.array_equal(rows, expected))
    block = (panel.ask[rows] - FIRST_TEST)//BLOCK
    groups = panel.family[rows]
    require(len(np.unique(groups)) == len(np.unique(np.column_stack((groups, block)), axis=0)))

    scored, y = labels_at(panel, rows, FINAL_READ)
    keep = np.isin(rows, scored)
    require(0 < len(scored) <= len(rows) <= panel.open_checks <= panel.scheduled)
    error = predictions[keep] - y[:, None, :]
    loss = np.mean(error**2, axis=2)
    _, inverse, counts = np.unique(groups[keep], return_inverse=True, return_counts=True)
    balanced = np.average(loss, axis=0, weights=1./counts[inverse])

    def breakdown(membership, n):
        require(set(np.unique(membership)) == set(range(n)))
        return np.stack([loss[membership == i].mean(axis=0) for i in range(n)])

    return Summary(panel.scheduled, panel.open_checks, len(rows), len(scored),
                   loss.mean(axis=0), balanced, breakdown(block[keep], len(STARTS)),
                   breakdown(panel.features.successor[scored], 2), error[:, :, -1].mean(axis=0))


def main():
    if len(sys.argv) != 1:
        raise SystemExit("This synthetic experiment accepts no arguments.")
    print("Synthetic only. Mean Brier loss at 1, 3 and 7 days after each check. Lower is better.")
    for scenario in SCENARIOS:
        result = evaluate(generate(scenario))
        print(f"\nSynthetic {scenario} scenario, {result.scheduled} planned visits, {result.open_checks} open,"
              f" {result.issued} eligible, {result.scored} scored")
        print(f"{'Method':<29}{'Visit':>10}{'Family':>10}{'Reopened':>11}{'Successor':>12}{'Gap at 7d':>12}")
        for k, name in enumerate(METHODS):
            print(f"{name:<29}{result.mean[k]:>10.5f}{result.per_family[k]:>10.5f}"
                  f"{result.by_episode[0,k]:>11.5f}{result.by_episode[1,k]:>12.5f}{result.calibration[k]:>+12.5f}")
        difference = result.by_block[:, 2] - result.by_block[:, 1]
        print("Synthetic episode minus original clock loss by fortnight",
              " ".join(f"{delta:+.5f}" for delta in difference))
        replicates = [result.mean]
        for seed in range(SEED + 1, SEED + 7):
            replicates.append(evaluate(generate(scenario, seed=seed)).mean)
        delta = np.array([scores[2] - scores[1] for scores in replicates])
        print(f"Synthetic paired loss difference across seven seeds, mean {delta.mean():+.5f},"
              f" range {delta.min():+.5f} to {delta.max():+.5f}")


if __name__ == "__main__":
    main()
