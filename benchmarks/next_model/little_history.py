"""Services with little history: how fast a counting curve learns a service, and what it should start from.

Why this is asked
-----------------
A forecast for a service the new system has barely seen rests on a
starting curve. The released model starts every service from the
all-services curve and lets the service's own cases take over (20 cases
of weight for the starting curve). Its trained half adds what the legacy
system knew. The requests concerned are few in development (3,779 from
services under 30 days old), so what happened to them says little about
which starting point is best. Winter will bring the next ones: the new
system has seen one snow request.

Three parts
-----------
1. What happened. Every development request, grouped by how many cases of
   its service the new system had seen that morning.
2. Another starting point: the team. The City's file names the team that
   handles each case. A service is given the curve of the team that
   usually handles it as its starting point, with or without scaling that
   curve to the service's own speed (tracking.scaled_start). The usual
   team of a service at a morning is the most common team among its cases
   opened before that morning. No request's own team is used.
3. A controlled experiment. A large, long-established service is made to
   look new, and the forecast for its real requests is compared with the
   forecast from its full history. Two versions:
     made young   only the cases it opened in the last D days are visible
     made rare    only one in k of its cases is visible, over all its history
   Everything else in the system stays as it was. Because the services
   are large, each condition is scored on about 20,000 requests instead
   of a few hundred. This part is about the counting curve only: refitting
   the trees for every condition would take days.

Starting points compared
------------------------
knows_nothing       the all-services curve, whatever the service
release_start       the service's own count, pulled toward the all-services curve (the released rule)
scaled_start        pulled toward the all-services curve scaled to the service's speed: one speed for all intervals
split_scaled        the same with two speeds, one for the first three days and one for everything later
team_start          pulled toward its usual team's curve
team_scaled         pulled toward its usual team's curve scaled to the service's speed (one speed)
team_split_scaled   the same with two speeds
full_history        the service curve with all of its history (part 3 only: what the made-up service is aiming for)

Where the two speeds come from. The first run of part 3 showed the scaled
start helping the 1-, 3- and 7-day questions and hurting the 30-day one
for a service with 3 to 14 days of history. little_history_legacy.py then
measured, in both systems, how much a service's early speed says about its
later speed: little in the legacy system and nothing or the opposite in
the new one once a week has passed. The split at three days was chosen
after seeing both. So was everything else about that variant, which is one
more reason its development scores are not a test of it.

Caveat on the team. The development table shows each case's team as it
stood when the snapshot was taken. If the City changes a case's team
while it is worked on, the usual team computed here could differ from
what the file showed on the morning. A prospective test must read the
team from each morning's own file.

Tables in reports/next_model/little_history/
--------------------------------------------
by_own_cases.csv           part 1: scores by how many of the service's cases had been seen
teams.csv                  how much of the difference between services the usual team and the usual department explain,
                           with the service counted in its own group and, what matters for a new service, without it
team_start.csv             part 2: the product's primary metric by population, against the released rule
team_start_by_horizon.csv  part 2: each horizon from 1 to 90 days
mature_services.csv        part 3: the services that are made young or rare
made_young.csv             part 3: by days of visible history
made_rare.csv              part 3: by share of cases visible
made_young_by_service.csv  part 3: the same per service
made_rare_by_service.csv

Run:  python benchmarks/next_model/little_history.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.features import daily_cutoffs, information_cutoff
from b311.models import TIME_SLOTS, time_slot
from b311.target import BIN_EDGES_DAYS, CLOSED
from benchmarks.next_model.common import (
    REFERENCE, RELEASED, REPORTS, SLOT_CURVE, TREES, load_new_system, paired, record_run, request_status, stored_forecasts, write,
)
from benchmarks.next_model.tracking import (
    DAY_NS, N_BINS, CountingReplay, Counts, counts_at, curves, cutoffs_ns, group_chances, overall_chances, scaled_start, utc_ns,
)

FOLDER = REPORTS / "little_history"
LEGACY_PRIOR = "curve_daily_slot_translated"           # stored by the strategy comparison: the time-slot curve started from each service's legacy curve
PRIMARY = (1, 3, 7)
HORIZONS = (1, 3, 7, 14, 30, 60, 90)
EDGE = {h: list(BIN_EDGES_DAYS).index(float(h)) for h in HORIZONS}
SERVICE_PRIOR, SLOT_PRIOR, TEAM_PRIOR = 20.0, 50.0, 20.0   # the first two are the release settings; a team's curve is pulled toward all services like a service's
SCALE_EVIDENCE = 5.0
SPLIT_AT_DAYS = 3.0
BLOCKS = (np.array(BIN_EDGES_DAYS) <= SPLIT_AT_DAYS, np.array(BIN_EDGES_DAYS) > SPLIT_AT_DAYS)
OWN_CASE_BANDS = [0, 30, 100, 300, 1000, 3000, np.inf]
MATURE_DAYS, MATURE_REQUESTS = 90, 500                  # a request counts once its service is 90 days old; a service is used if it has 500 such scored requests
YOUNG_DAYS = (1, 3, 7, 14, 28, 56)
RARE_ONE_IN = (100, 30, 10, 3)
RARE_REPEATS = 3
METHODS = ("knows_nothing", "release_start", "scaled_start", "split_scaled", "team_start", "team_scaled", "team_split_scaled")
CHALLENGERS = METHODS[2:]


def one_group(at_risk: np.ndarray, closed: np.ndarray, competing: np.ndarray) -> Counts:
    """Counts of one service, shape (mornings, intervals), as the one-group object the curve functions take."""
    return Counts(at_risk[:, None, :], closed[:, None, :], competing[:, None, :])


def chances_from(pool: Counts):
    """All-cases chances of a pool given as one group (mornings, 1, intervals) -> (mornings, intervals)."""
    return overall_chances(pool)


def starting_points(own: Counts, everyone: Counts, team: Counts):
    """Closing curves of one service under each starting point. Counts are one-group objects of the same mornings.

    ``everyone`` and ``team`` already hold the service's visible cases and none of its hidden ones.
    """
    all_chances = chances_from(everyone)                                                   # (mornings, intervals) twice
    wide = lambda chances: (chances[0][:, None, :], chances[1][:, None, :])
    team_chances = group_chances(team, TEAM_PRIOR, toward=wide(all_chances))             # a team's curve is itself pulled toward all services
    out = {
        "knows_nothing": wide(all_chances),
        "release_start": group_chances(own, SERVICE_PRIOR, toward=wide(all_chances)),
        "scaled_start": group_chances(own, SERVICE_PRIOR, toward=scaled_start(own, SCALE_EVIDENCE, base=all_chances)),
        "split_scaled": group_chances(own, SERVICE_PRIOR, toward=scaled_start(own, SCALE_EVIDENCE, base=all_chances, blocks=BLOCKS)),
        "team_start": group_chances(own, SERVICE_PRIOR, toward=team_chances),
        "team_scaled": group_chances(own, SERVICE_PRIOR, toward=scaled_start(own, SCALE_EVIDENCE, base=team_chances)),
        "team_split_scaled": group_chances(own, SERVICE_PRIOR, toward=scaled_start(own, SCALE_EVIDENCE, base=team_chances, blocks=BLOCKS)),
    }
    return {name: curves(*chances)[:, 0, :] for name, chances in out.items()}              # (mornings, intervals)


def usual_group(labels: np.ndarray, service_code: np.ndarray, opened_ns: np.ndarray, mornings_ns: np.ndarray, n_services: int):
    """The group (a team, a legacy "reason") most common among each service's cases opened before each morning.

    Returns (group index per morning and service, -1 where the service has no labelled case yet; the group names).
    Cases labelled "unknown" do not vote.
    """
    names = sorted(set(labels) - {"unknown"}); index = {name: i for i, name in enumerate(names)}
    seen = np.zeros((len(mornings_ns), n_services, len(names)))
    pairs = pd.DataFrame({"service": service_code, "group": pd.Series(labels).map(index).to_numpy(), "opened": opened_ns}).dropna(subset=["group"])
    for (s, g), part in pairs.groupby(["service", "group"]):
        seen[:, int(s), int(g)] = np.searchsorted(np.sort(part["opened"].to_numpy()), mornings_ns, side="left")
    return np.where(seen.sum(axis=2) > 0, seen.argmax(axis=2), -1), names


def pooled_by_group(service_counts: Counts, usual: np.ndarray, n_groups: int) -> Counts:
    """Counts of each group at each morning: the sum over the services whose usual group it is that morning."""
    member = np.zeros(usual.shape + (n_groups,))
    m_index, s_index = np.nonzero(usual >= 0)
    member[m_index, s_index, usual[m_index, s_index]] = 1.0
    return Counts(*(np.einsum("msg,msj->mgj", member, part) for part in (service_counts.at_risk, service_counts.closed, service_counts.competing)))


def window_counts(opened_ns: np.ndarray, time_days: np.ndarray, state: np.ndarray, ended_ns: np.ndarray, mornings_ns: np.ndarray, days: float):
    """Counts of one service at each morning when only the cases it opened in the last ``days`` days are visible.

    The arrays must be sorted by opening time. Returns (at risk, closed, handed off), each of shape (mornings, intervals).
    """
    parts = np.zeros((3, len(mornings_ns), N_BINS))
    for m, morning in enumerate(mornings_ns):
        a, b = np.searchsorted(opened_ns, morning - int(round(days * DAY_NS)), side="left"), np.searchsorted(opened_ns, morning, side="left")
        c = counts_at(opened_ns[a:b], time_days[a:b], state[a:b], int(morning), ended_ns=ended_ns[a:b])
        parts[0, m], parts[1, m], parts[2, m] = c.at_risk[0, 0], c.closed[0, 0], c.competing[0, 0]
    return tuple(parts)


def made_new(visible, full, everyone: Counts, group_pool):
    """Closing curves of one service whose history is partly hidden, under each starting point.

    ``visible`` and ``full`` are the service's visible and real counts, ``group_pool`` the real counts of its usual group (each a
    triple of arrays, mornings by intervals), ``everyone`` the real all-services counts as a one-group object. The hidden cases
    are taken out of the all-services pool and out of the group's pool before either is used.
    """
    hidden = tuple(real - seen for real, seen in zip(full, visible))
    without = lambda pool: one_group(*(part - gone for part, gone in zip(pool, hidden)))
    return starting_points(one_group(*visible), without((everyone.at_risk[:, 0], everyone.closed[:, 0], everyone.competing[:, 0])), without(group_pool))


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    prep = load_new_system(log=lambda m: print(m, flush=True))
    status_all = request_status(prep)
    stored = stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, TREES, RELEASED, LEGACY_PRIOR], with_curves=True)
    rows = stored[REFERENCE].index.to_numpy()
    cases = prep.cases
    opened = cases["opened_at"]
    assert opened.iloc[rows].max() < FINAL_HOLDOUT_START
    folds = make_folds()

    service = cases["service_raw"].astype("object").where(cases["service_raw"].notna(), "unknown")
    names = sorted(service.unique()); code = {name: i for i, name in enumerate(names)}
    service_code = service.map(code).to_numpy()
    slot_code = pd.Series(time_slot(prep.features)).map({name: i for i, name in enumerate(TIME_SLOTS)}).to_numpy()
    n_services, n_slots = len(names), len(TIME_SLOTS)
    cell = service_code * n_slots + slot_code
    opened_ns = utc_ns(cases["opened_at_utc"]); ended_ns = utc_ns(cases["closed_at_utc"])
    time_days_all = prep.outcomes["time_days"].to_numpy(); state_all = prep.outcomes["state"].to_numpy()
    engine = CountingReplay(opened_ns, time_days_all, state_all, cell, n_groups=n_services * n_slots, ended_ns=ended_ns)
    mornings = daily_cutoffs(folds[0].train_cutoff, folds[-1].test_end)
    utc = cutoffs_ns(mornings)
    morning_of = pd.Index(mornings).get_indexer(information_cutoff(opened.iloc[rows]))
    assert (morning_of >= 0).all()
    n_mornings = len(mornings)

    plain = engine.counts(utc, None)
    fold_slots = lambda a: a.reshape(a.shape[0], n_services, n_slots, N_BINS).sum(axis=2)
    service_counts = Counts(fold_slots(plain.at_risk), fold_slots(plain.closed), fold_slots(plain.competing))
    everyone = Counts(*(part.sum(axis=1, keepdims=True) for part in (service_counts.at_risk, service_counts.closed, service_counts.competing)))
    all_chances = chances_from(everyone)

    # ---------------------------------------------------------------- the usual team of each service, as known each morning
    team = cases["team_raw"].astype("object").where(cases["team_raw"].notna(), "unknown")
    department = cases["department_raw"].astype("object").where(cases["department_raw"].notna(), "unknown")
    usual_team, team_names = usual_group(team.to_numpy(), service_code, opened_ns, utc, n_services)       # (mornings, services); -1: no case with a team yet
    team_counts = pooled_by_group(service_counts, usual_team, len(team_names))
    wide_all = (all_chances[0][:, None, :], all_chances[1][:, None, :])
    team_chances = group_chances(team_counts, TEAM_PRIOR, toward=wide_all)                 # (mornings, teams, intervals)
    lookup = np.maximum(usual_team, 0)
    take = lambda chances: np.where((usual_team >= 0)[:, :, None], np.take_along_axis(chances, lookup[:, :, None], axis=1), 0.0)
    service_team = tuple(np.where((usual_team >= 0)[:, :, None], take(part), base[:, None, :]) for part, base in zip(team_chances, all_chances))
    stable = float((usual_team[0][usual_team[0] >= 0] == usual_team[-1][usual_team[0] >= 0]).mean())
    print(f"{len(team_names)} teams; {int((usual_team[-1] >= 0).sum())} of {n_services} services have a usual team at the last morning; "
          f"{stable:.1%} of services kept the same usual team from the first morning to the last")

    # ---------------------------------------------------------------- part 2 curves: service level, then the time slot on top, then averaged with the trees
    spread = lambda chances: tuple(np.repeat(part, n_slots, axis=1) for part in chances)
    at_slot = lambda chances: curves(*chances)[morning_of, cell[rows]]
    service_level = {
        "release_start": group_chances(service_counts, SERVICE_PRIOR),
        "scaled_start": group_chances(service_counts, SERVICE_PRIOR, toward=scaled_start(service_counts, SCALE_EVIDENCE)),
        "split_scaled": group_chances(service_counts, SERVICE_PRIOR, toward=scaled_start(service_counts, SCALE_EVIDENCE, blocks=BLOCKS)),
        "team_start": group_chances(service_counts, SERVICE_PRIOR, toward=service_team),
        "team_scaled": group_chances(service_counts, SERVICE_PRIOR, toward=scaled_start(service_counts, SCALE_EVIDENCE, base=service_team)),
        "team_split_scaled": group_chances(service_counts, SERVICE_PRIOR, toward=scaled_start(service_counts, SCALE_EVIDENCE, base=service_team, blocks=BLOCKS)),
    }
    as_stored = lambda name: np.vstack(stored[name]["cif"].to_numpy()).astype("float64")
    trees = as_stored(TREES)
    forecasts = {"knows_nothing": curves(*all_chances)[morning_of], "reference": as_stored(REFERENCE), "stored_trees": trees, "released": as_stored(RELEASED),
                 "slot_legacy_prior": as_stored(LEGACY_PRIOR)}
    forecasts["blend_legacy_prior"] = (forecasts["slot_legacy_prior"] + trees) / 2.0
    for name, chances in service_level.items():
        forecasts[f"slot_{name}"] = at_slot(group_chances(plain, SLOT_PRIOR, toward=spread(chances)))
        forecasts[f"blend_{name}"] = (forecasts[f"slot_{name}"] + trees) / 2.0
    rebuilt = float(np.abs(forecasts["slot_release_start"] - as_stored(SLOT_CURVE)).max())
    assert rebuilt < 1e-6 and float(np.abs(forecasts["blend_release_start"] - forecasts["released"]).max()) < 1e-6, "the replay does not reproduce the released model"

    # ---------------------------------------------------------------- outcomes and populations
    outcomes = prep.outcomes.iloc[rows].reset_index(drop=True)
    time_days = outcomes["time_days"].to_numpy(); closed = outcomes["state"].to_numpy() == CLOSED; follow = outcomes["follow_up_days"].to_numpy()
    y = {h: np.where(follow >= h, (closed & (time_days <= h)).astype("float64"), np.nan) for h in HORIZONS}
    opened_rows = opened.iloc[rows].reset_index(drop=True)
    status = status_all[rows]
    age = np.nan_to_num(prep.features["svc_history_days"].to_numpy()[rows], nan=0.0)
    recent_cases = np.nan_to_num(prep.features["svc_n_7d"].to_numpy()[rows], nan=0.0)
    service_rows = service_code[rows]
    cohort7 = ~np.isnan(y[1]) & ~np.isnan(y[3]) & ~np.isnan(y[7])
    by_service_opened = {s: np.sort(opened_ns[service_code == s]) for s in range(n_services)}
    own_cases = np.array([np.searchsorted(by_service_opened[s], utc[m], side="left") for s, m in zip(service_rows, morning_of)])
    populations = {
        "all requests": np.ones(len(rows), dtype=bool), "answered requests": status == "supported", "limited (counts shown)": status == "limited",
        "unsupported (no number shown)": status == "unsupported", "service under 30 days old": age < 30,
        "rare: 30+ days old, under 100 recent cases": (age >= 30) & (recent_cases < 100), "under 100 own cases that morning": own_cases < 100,
    }
    gap = {(name, h): (cif[:, EDGE[h]] - y[h]) ** 2 for name, cif in forecasts.items() for h in HORIZONS}
    primary = {name: (gap[(name, 1)] + gap[(name, 3)] + gap[(name, 7)]) / 3.0 for name in forecasts}

    # ---------------------------------------------------------------- part 1: what happened, by how much of the service had been seen
    out = []
    band = np.digitize(own_cases, OWN_CASE_BANDS[1:-1])
    labels = [f"{int(a):,} to {int(b) - 1:,}" if np.isfinite(b) else f"{int(a):,} or more" for a, b in zip(OWN_CASE_BANDS[:-1], OWN_CASE_BANDS[1:])]
    shown = ["knows_nothing", "reference", "slot_release_start", "stored_trees", "released", "slot_legacy_prior", "blend_scaled_start", "blend_split_scaled", "blend_team_start",
             "blend_team_split_scaled"]
    for b, label in enumerate(labels):
        use = cohort7 & (band == b)
        if use.sum() < 100:
            continue
        row = {"own_cases_seen": label, "requests": int(use.sum()), "services": int(len(set(service_rows[use]))), "answered": float((status[use] == "supported").mean())}
        for name in shown:
            row[name] = float(primary[name][use].mean())
        row["released_gain_over_knowing_nothing_pct"] = 100.0 * (1.0 - row["released"] / row["knows_nothing"])
        use30 = ~np.isnan(y[30]) & (band == b)
        row.update(requests_30d=int(use30.sum()), **{f"{name}_30d": float(gap[(name, 30)][use30].mean()) if use30.sum() >= 100 else np.nan for name in ("knows_nothing", "reference", "released")})
        out.append(row)
    by_own = pd.DataFrame(out)
    write(by_own, FOLDER, "by_own_cases")
    print("\nPART 1. PRIMARY METRIC BY HOW MANY CASES OF THE SERVICE HAD BEEN SEEN THAT MORNING (lower is better)")
    print(by_own[["own_cases_seen", "requests", "services", "answered"] + shown + ["released_gain_over_knowing_nothing_pct"]].round(4).to_string(index=False))

    # ---------------------------------------------------------------- how much the usual team explains
    everything = pd.DataFrame({"service": service.to_numpy(), "team": team.to_numpy(), "department": department.to_numpy(), "time": time_days_all,
                               "closed": state_all == CLOSED, "follow": prep.outcomes["follow_up_days"].to_numpy()})
    out = []
    for h in (1, 7, 30):
        old = everything[everything["follow"] >= h]
        done = (old["closed"] & (old["time"] <= h)).astype("float64")
        per = old.assign(done=done).groupby("service").agg(n=("done", "size"), share=("done", "mean"), team=("team", lambda s: s.value_counts().index[0]),
                                                           department=("department", lambda s: s.value_counts().index[0]))
        overall = float(done.mean())
        for grouping in ("department", "team"):
            closed_in_group = (per["n"] * per["share"]).groupby(per[grouping]).transform("sum"); cases_in_group = per["n"].groupby(per[grouping]).transform("sum")
            with_itself = closed_in_group / cases_in_group
            others = cases_in_group - per["n"]                                              # the group without the service: what a new service could borrow
            from_the_others = ((closed_in_group - per["n"] * per["share"]) / others.where(others > 0)).fillna(overall)
            for label, part, weights in (("all services, weighted by cases", per, per["n"]), ("services under 300 cases, each counting once", per[per["n"] < 300], None)):
                w = np.ones(len(part)) if weights is None else weights.loc[part.index].to_numpy()
                total = float((w * (part["share"] - overall) ** 2).sum())
                left = lambda fitted: float((w * (part["share"] - fitted.loc[part.index]) ** 2).sum())
                out.append({"horizon_days": h, "grouping": f"usual {grouping}", "services": label, "number_of_services": int(len(part)), "groups": int(per[grouping].nunique()),
                            "explained_by_the_group_with_the_service_in_it": 1.0 - left(with_itself) / total,
                            "explained_by_the_other_services_of_the_group": 1.0 - left(from_the_others) / total})
    teams_table = pd.DataFrame(out)
    in_usual = everything.assign(usual=everything["service"].map(everything.groupby("service")["team"].agg(lambda s: s.value_counts().index[0])))
    share_in_usual_team = float((in_usual["team"] == in_usual["usual"]).mean())
    write(teams_table, FOLDER, "teams")
    print(f"\nHOW MUCH OF THE DIFFERENCE BETWEEN SERVICES A GROUPING EXPLAINS ({share_in_usual_team:.1%} of cases are with their service's usual team)")
    print(teams_table.pivot_table(index=["services", "grouping"], columns="horizon_days",
                                  values=["explained_by_the_group_with_the_service_in_it", "explained_by_the_other_services_of_the_group"]).round(3).to_string())

    # ---------------------------------------------------------------- part 2: scores of the starting points on the real requests
    compare = {**{f"slot_{name}": "slot_release_start" for name in CHALLENGERS}, "slot_legacy_prior": "slot_release_start",
               **{f"blend_{name}": "released" for name in CHALLENGERS}, "blend_legacy_prior": "released"}
    out = []
    for population, mask in populations.items():
        use = cohort7 & mask
        for name in ["knows_nothing", "reference", "slot_release_start", "stored_trees", "released"] + list(compare):
            row = {"population": population, "model": name, "cases": int(use.sum()), "primary_brier": float(primary[name][use].mean())}
            if name in compare:
                d = paired(primary[name][use], primary[compare[name]][use], opened_rows[use])
                row.update(compared_with=compare[name], difference=d["difference"], ci_low=d["ci_low"], ci_high=d["ci_high"],
                           difference_pct=100.0 * d["difference"] / float(primary[compare[name]][use].mean()))
            out.append(row)
    team_start = pd.DataFrame(out)
    write(team_start, FOLDER, "team_start")
    out = []
    for population, mask in populations.items():
        for h in HORIZONS:
            use = mask & ~np.isnan(y[h]) & (cohort7 if h in PRIMARY else True)
            if use.sum() < 300:
                continue
            for name, against in compare.items():
                d = paired(gap[(name, h)][use], gap[(against, h)][use], opened_rows[use])
                out.append({"population": population, "horizon_days": h, "model": name, "compared_with": against, "cases": int(use.sum()), "brier": float(gap[(name, h)][use].mean()),
                            "forecast_minus_closed": float(forecasts[name][use, EDGE[h]].mean() - y[h][use].mean()), "difference": d["difference"], "ci_low": d["ci_low"],
                            "ci_high": d["ci_high"], "difference_pct": 100.0 * d["difference"] / float(gap[(against, h)][use].mean())})
    team_by_horizon = pd.DataFrame(out)
    write(team_by_horizon, FOLDER, "team_start_by_horizon")
    print("\nPART 2. STARTING POINTS ON THE REAL REQUESTS: change in the primary metric (percent; negative = better)")
    print("counting half alone against the released counting half, and averaged with the stored trees against the released model")
    print(team_start[team_start["model"].isin(compare)].pivot_table(index="model", columns="population", values="difference_pct", sort=False).round(2).to_string())
    stars = team_start[team_start["model"].isin(compare)].assign(clear=lambda t: np.where((t["ci_high"] < 0) | (t["ci_low"] > 0), "*", ""))
    print("intervals that exclude zero:", ", ".join(f"{r.model} / {r.population}" for r in stars.itertuples() if r.clear) or "none")
    print("\nBY HORIZON, averaged with the stored trees against the released model (percent)")
    part = team_by_horizon[team_by_horizon["model"].str.startswith("blend_") & team_by_horizon["population"].isin(["all requests", "service under 30 days old", "under 100 own cases that morning"])]
    print(part.pivot_table(index=["population", "model"], columns="horizon_days", values="difference_pct", sort=False).round(2).to_string())

    # ---------------------------------------------------------------- part 3: large services made to look new
    first_case = pd.Series(opened.to_numpy(), index=service.to_numpy()).groupby(level=0).min()
    old_enough = age >= MATURE_DAYS                                                         # the request arrived when its service had 90 days of history
    scored = pd.Series(service.to_numpy()[rows][cohort7 & old_enough]).value_counts()
    mature = sorted(name for name in names if name != "unknown" and name in scored.index and scored[name] >= MATURE_REQUESTS)
    of_service = lambda name: (service_rows == code[name]) & old_enough
    # The columns that start with an underscore are the numbers behind two shares. write() checks the shares against them and does not publish them.
    # The day of a service's first case is not in the table: it is one request's own date.
    mature_table = pd.DataFrame([{"service": name, "cases_in_development": int((service == name).sum()),
                                  "scored_requests": int(scored[name]), "usual_team": team_names[usual_team[-1, code[name]]] if usual_team[-1, code[name]] >= 0 else "",
                                  "_own_cases": float(service_counts.at_risk[-1, code[name], 0]),
                                  "_team_cases": float(max(team_counts.at_risk[-1, max(usual_team[-1, code[name]], 0), 0], 1.0)),
                                  "share_of_its_usual_team": float(service_counts.at_risk[-1, code[name], 0] / max(team_counts.at_risk[-1, max(usual_team[-1, code[name]], 0), 0], 1.0)),
                                  "closed_within_7d": float(np.nanmean(y[7][of_service(name)])), "_n_30d": int((~np.isnan(y[30][of_service(name)])).sum()),
                                  "closed_within_30d": float(np.nanmean(y[30][of_service(name)]))}
                                 for name in mature])
    write(mature_table, FOLDER, "mature_services")
    print(f"\nPART 3. {len(mature)} LARGE SERVICES MADE TO LOOK NEW ({int((cohort7 & np.isin(service_rows, [code[n] for n in mature]) & old_enough).sum()):,} scored requests)")
    print(mature_table.round(3).to_string(index=False))

    full_curves = curves(*service_level["release_start"])                                   # (mornings, services, intervals): what each service's full history says
    rng_key = np.random.default_rng(20261223).integers(0, 1_000_000, len(cases))            # one fixed random number per case, so "one in k" is repeatable

    def losses_for(name: str, visible_counts):
        """Per-request squared errors of one service under each starting point, given its visible counts at every morning."""
        s = code[name]
        mine = of_service(name)
        t = usual_team[:, s]
        team_pool = tuple(np.where((t >= 0)[:, None], part[np.arange(n_mornings), np.maximum(t, 0)], everyone_part[:, 0])
                          for part, everyone_part in zip((team_counts.at_risk, team_counts.closed, team_counts.competing), (everyone.at_risk, everyone.closed, everyone.competing)))
        made = made_new(visible_counts, (service_counts.at_risk[:, s], service_counts.closed[:, s], service_counts.competing[:, s]), everyone, team_pool)
        made["full_history"] = full_curves[:, s, :]
        at = morning_of[mine]
        return mine, {method: {h: (curve[at, EDGE[h]] - y[h][mine]) ** 2 for h in (1, 3, 7, 30)} for method, curve in made.items()}, float(visible_counts[0][at, 0].mean())

    def visible_young(name: str, days: int):
        of = np.flatnonzero(service_code == code[name]); of = of[np.argsort(opened_ns[of], kind="stable")]
        return window_counts(opened_ns[of], time_days_all[of], state_all[of], ended_ns[of], utc, days)

    def visible_rare(one_in: int, repeat: int):
        keep = np.isin(service_code, [code[name] for name in mature]) & (rng_key % one_in == repeat)
        thin = CountingReplay(opened_ns[keep], time_days_all[keep], state_all[keep], service_code[keep], n_groups=n_services, ended_ns=ended_ns[keep]).counts(utc, None)
        return lambda name: (thin.at_risk[:, code[name]], thin.closed[:, code[name]], thin.competing[:, code[name]])

    def experiment(kind: str, levels, visible_for):
        """Score every level of one experiment. ``visible_for(level)`` returns a list of functions name -> visible counts (one per repeat)."""
        pooled, per_service = [], []
        for level in levels:
            repeats = visible_for(level)
            loss = {method: {h: np.full(len(rows), np.nan) for h in (1, 3, 7, 30)} for method in METHODS + ("full_history",)}
            seen_cases = {}
            for name in mature:
                runs = [losses_for(name, visible(name)) for visible in repeats]
                mine = runs[0][0]
                seen_cases[name] = float(np.mean([r[2] for r in runs]))
                for method in loss:
                    for h in (1, 3, 7, 30):
                        loss[method][h][mine] = np.mean([r[1][method][h] for r in runs], axis=0)       # the average over repeats, request by request
            in_experiment = np.isin(service_rows, [code[name] for name in mature]) & old_enough
            prim = {method: (loss[method][1] + loss[method][3] + loss[method][7]) / 3.0 for method in loss}
            for scope, mask in [("all of them", in_experiment)] + [(name, of_service(name)) for name in mature]:
                use7, use30 = mask & cohort7, mask & ~np.isnan(y[30])
                floor, ceiling = float(prim["knows_nothing"][use7].mean()), float(prim["full_history"][use7].mean())
                floor30, ceiling30 = float(loss["knows_nothing"][30][use30].mean()), float(loss["full_history"][30][use30].mean())
                for method in loss:
                    score, score30 = float(prim[method][use7].mean()), float(loss[method][30][use30].mean())
                    row = {"experiment": kind, "level": level, "service": scope, "method": method, "requests": int(use7.sum()),
                           "visible_cases": float(np.mean([seen_cases[name] for name in mature])) if scope == "all of them" else seen_cases[scope],
                           "primary_brier": score, "share_of_full_history_gain": (floor - score) / (floor - ceiling) if floor > ceiling else np.nan,
                           "requests_30d": int(use30.sum()), "brier_30d": score30,
                           "share_of_full_history_gain_30d": (floor30 - score30) / (floor30 - ceiling30) if floor30 > ceiling30 else np.nan}
                    if scope == "all of them" and method in CHALLENGERS:
                        d = paired(prim[method][use7], prim["release_start"][use7], opened_rows[use7]); d30 = paired(loss[method][30][use30], loss["release_start"][30][use30], opened_rows[use30])
                        row.update(vs_release_start=d["difference"], ci_low=d["ci_low"], ci_high=d["ci_high"], vs_release_start_pct=100.0 * d["difference"] / float(prim["release_start"][use7].mean()),
                                   vs_release_start_30d=d30["difference"], ci_low_30d=d30["ci_low"], ci_high_30d=d30["ci_high"],
                                   vs_release_start_30d_pct=100.0 * d30["difference"] / float(loss["release_start"][30][use30].mean()))
                    (pooled if scope == "all of them" else per_service).append(row)
            print(f"  {kind} {level}: done ({time.time() - started:.0f}s)", flush=True)
        return pd.DataFrame(pooled), pd.DataFrame(per_service)

    young, young_by_service = experiment("made young: days of history visible", YOUNG_DAYS, lambda days: [lambda name, days=days: visible_young(name, days)])
    rare, rare_by_service = experiment("made rare: one case in", RARE_ONE_IN, lambda one_in: [visible_rare(one_in, r) for r in range(RARE_REPEATS)])
    write(young, FOLDER, "made_young"); write(young_by_service, FOLDER, "made_young_by_service")
    write(rare, FOLDER, "made_rare"); write(rare_by_service, FOLDER, "made_rare_by_service")
    for table, label in ((young, "MADE YOUNG (days of history visible)"), (rare, "MADE RARE (one case in k visible)")):
        print(f"\n{label}: primary metric, and the share of the full-history gain each starting point recovers")
        print(table.pivot_table(index="level", columns="method", values="primary_brier", sort=False).round(4).to_string())
        print(table.pivot_table(index="level", columns="method", values="share_of_full_history_gain", sort=False).round(3).to_string())
        print("visible cases:", table.groupby("level", sort=False)["visible_cases"].first().round(0).to_dict())
        print("the 30-day question:")
        print(table.pivot_table(index="level", columns="method", values="share_of_full_history_gain_30d", sort=False).round(3).to_string())
        print("against the released starting point (percent, with 95% intervals of the difference):")
        print(table[table["method"].isin(CHALLENGERS)][["level", "method", "vs_release_start_pct", "ci_low", "ci_high", "vs_release_start_30d_pct", "ci_low_30d", "ci_high_30d"]]
              .round(5).to_string(index=False))

    pick = lambda table, level, method, column: round(float(table[(table["level"] == level) & (table["method"] == method)][column].iloc[0]), 4)
    record_run("little_history", prep.snapshot,
               {"service_prior": SERVICE_PRIOR, "slot_prior": SLOT_PRIOR, "team_prior": TEAM_PRIOR, "scale_evidence": SCALE_EVIDENCE, "mature_services": mature,
                "young_days": list(YOUNG_DAYS), "rare_one_in": list(RARE_ONE_IN), "rare_repeats": RARE_REPEATS, "trees": "stored forecasts of gbm_joint_flag, unchanged"},
               {"largest_difference_from_stored_slot_curve": rebuilt,
                "blends_vs_released_pct": {name: {population: round(float(team_start[(team_start["model"] == name) & (team_start["population"] == population)]["difference_pct"].iloc[0]), 3)
                                                  for population in populations} for name in compare if name.startswith("blend_")},
                "made_young_share_of_full_history_gain": {str(level): {method: pick(young, level, method, "share_of_full_history_gain") for method in METHODS} for level in YOUNG_DAYS},
                "made_rare_share_of_full_history_gain": {str(level): {method: pick(rare, level, method, "share_of_full_history_gain") for method in METHODS} for level in RARE_ONE_IN},
                "other_services_of_the_team_explain_7d": {label.split(",")[0]: round(float(teams_table[(teams_table["horizon_days"] == 7) & (teams_table["grouping"] == "usual team")
                                                                                              & (teams_table["services"] == label)]["explained_by_the_other_services_of_the_group"].iloc[0]), 3)
                                                          for label in teams_table["services"].unique()}},
               time.time() - started)
    print(f"\ntables in {FOLDER}; {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
