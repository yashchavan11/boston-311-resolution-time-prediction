"""What does it mean that a request is closed, and does the record stay as it is?

Part of Yash's decision of 24 December 2026, section 8: administrative closure against actual resolution, reassignments and reopened
cases. The City's file says that a request was closed, and whether it was marked resolved or noted (acknowledged, with no work
recorded). It does not say whether the problem was gone. Two sources say something about it.

1. THE SPOT AFTERWARDS (again_at_the_spot.csv, again_by_service.csv)
   If closing a request dealt with the problem, the spot should be reported less often afterwards than before. For every closed
   request: was there another request of the same service within about 30 metres in the 14 days before it was filed, and was there one
   in the 14 days after it was closed? A busy corner is busy before and after, so the two are compared with each other, and closures
   marked resolved with closures marked noted, service by service. Volumes grew over the period, which pushes "after" up for both kinds
   alike. This is a comparison and not an experiment: the City does not choose at random what it marks as noted.

2. THE SHARE MARKED RESOLVED, AS A PAGE WOULD STATE IT (resolved_share.csv)
   "Of the recent requests of this type that the City closed, 78% were marked resolved." Taken from the eight weeks before a date, is
   it still right in the two weeks after it? Held to the limit used everywhere in this research: within 10 points, on at least 200
   closures before and 100 after.

3. THE RECORD NINE MONTHS LATER (records_later.csv, still_open_in_march.csv)
   The legacy files of 2015 to 2024 exist as they were in March 2026 and as they were in December 2026: two pictures of the same cases.
   How many cases disappeared, were opened again, had their closing time, type, team queue or department changed? And of the cases still
   open in March, how many were closed by the end of development, and what else had changed in them?

Development requests for 1 and 2. For 3, legacy cases only, and a closure recorded after development ended counts as not yet closed. The
free text of a closing note is not read. Coordinates are used to measure distances between requests and are never written. Everything
here is descriptive.

Run:  python benchmarks/new_modeling/closure_meaning.py
"""
import sys
import time as clock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.asof import cutoff_to_utc
from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START
from b311.experiments import make_folds
from b311.snapshot import SnapshotStore
from b311.target import CLOSED
from benchmarks.new_modeling.common import REPORTS, SmallGroupFound, data_root, load_development, load_new_system, record_run, rule as small_groups, say, show, snapshot_of, write
from benchmarks.new_modeling.recoverable import Groups, publish, safe_together
from benchmarks.new_modeling.target_dates import EARLIER_IMPORT, boston_from_utc

FOLDER = REPORTS / "closure_meaning"
WITHIN_METRES, WINDOW_DAYS = 30.0, 14.0
MIN_KIND = 100                                     # a service is compared by name with at least this many closures of each kind
BEFORE_WEEKS, MIN_BEFORE, MIN_AFTER, TOLERANCE = 8, 200, 100, 0.10
METRES_PER_DEGREE = 111_320.0
MIDDLE_OF_BOSTON = 42.33                           # latitude, only to turn degrees of longitude into metres
KINDS = ("resolved", "noted")


def metres(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Points in metres on a flat map. Over a city the error is far below the 30 metres it is used for."""
    return np.column_stack([np.asarray(longitude, dtype="float64") * METRES_PER_DEGREE * np.cos(np.radians(MIDDLE_OF_BOSTON)), np.asarray(latitude, dtype="float64") * METRES_PER_DEGREE])


def reported_around(points: np.ndarray, opened: np.ndarray, closed: np.ndarray, asked: np.ndarray, within: float = WITHIN_METRES, days: float = WINDOW_DAYS):
    """For each request in ``asked``: was the same spot reported in the ``days`` before it was filed, and in the ``days`` after it was closed?

    ``points`` are the places of all requests of one service, ``opened`` and ``closed`` their times in days. The request itself does not
    count, and neither does one that was filed while it was open.
    """
    from scipy.spatial import cKDTree
    near = cKDTree(points).query_ball_point(points[asked], r=within)
    before, after = np.zeros(len(asked), dtype=bool), np.zeros(len(asked), dtype=bool)
    for k, (i, neighbours) in enumerate(zip(asked, near)):
        others = opened[[j for j in neighbours if j != i]]
        before[k] = bool(((others < opened[i]) & (others >= opened[i] - days)).any())
        after[k] = bool(((others > closed[i]) & (others <= closed[i] + days)).any())
    return before, after


def same_mix(share_by_service: pd.Series, weights: pd.Series) -> float:
    """The average of per-service shares under given service weights, so that two kinds of closure are compared on the same mix of services."""
    weights = weights.reindex(share_by_service.index).fillna(0.0)
    return float((share_by_service * weights).sum() / weights.sum())


def main() -> int:
    started = clock.time()
    dev = load_development(log=lambda m: say(m))
    snapshot = snapshot_of(dev)
    prep = load_new_system(dev, log=lambda m: None)
    cases, outcomes = prep.cases.reset_index(drop=True), prep.outcomes.reset_index(drop=True)
    store = SnapshotStore(data_root() / "snapshots")
    service = cases["service_raw"].astype("object").where(cases["service_raw"].notna(), "unknown").to_numpy()
    kind = cases["closure_class"].astype(str).to_numpy()
    is_closed = outcomes["state"].to_numpy() == CLOSED
    opened = ((cases["opened_at_utc"] - pd.Timestamp("2025-01-01", tz="UTC")) / pd.Timedelta(days=1)).to_numpy()
    closed = np.where(is_closed, opened + outcomes["time_days"].to_numpy(), np.inf)
    end = (cutoff_to_utc(FINAL_HOLDOUT_START) - pd.Timestamp("2025-01-01", tz="UTC")) / pd.Timedelta(days=1)
    groups = Groups(len(cases))

    # ================================================================ 1. the spot afterwards
    raw = pd.read_csv(store.resource_path(store.load_manifest(DEVELOPMENT_SNAPSHOT), "new_system"), usecols=["case_id", "latitude", "longitude"], dtype="string").drop_duplicates("case_id").set_index("case_id")
    place = raw.reindex(cases["case_id"].astype("string"))
    points = metres(pd.to_numeric(place["latitude"], errors="coerce").to_numpy(), pd.to_numeric(place["longitude"], errors="coerce").to_numpy())
    has_point = ~np.isnan(points).any(axis=1)
    del raw, place
    before, after, used = np.zeros(len(cases), dtype=bool), np.zeros(len(cases), dtype=bool), np.zeros(len(cases), dtype=bool)
    for name in sorted(set(service) - {"unknown"}):
        mine = np.flatnonzero((service == name) & has_point)
        if len(mine) < MIN_KIND:
            continue
        began = np.quantile(opened[mine], 0.01)                                             # when the service got going in the new system
        both_seen = is_closed[mine] & np.isin(kind[mine], KINDS) & (opened[mine] - WINDOW_DAYS >= began) & (closed[mine] + WINDOW_DAYS <= end)
        asked = np.flatnonzero(both_seen)
        if len(asked):
            b, a = reported_around(points[mine], opened[mine], closed[mine], asked)
            used[mine[asked]] = True; before[mine[asked]] = b; after[mine[asked]] = a
    frame = pd.DataFrame({"service": service, "kind": kind, "before": before, "after": after})[used]
    per = frame.groupby(["service", "kind"]).agg(n=("after", "size"), before=("before", "mean"), after=("after", "mean")).reset_index()
    comparable = sorted(name for name, part in per.groupby("service") if set(part["kind"]) >= set(KINDS) and part["n"].min() >= MIN_KIND)
    inside = frame[frame["service"].isin(comparable)]
    mix = inside[inside["kind"] == "noted"]["service"].value_counts()                      # both kinds on the mix of services of the noted ones
    table_rows = []
    for k in KINDS:
        part = inside[inside["kind"] == k]
        shares = safe_together({"before": part["before"].to_numpy(), "after": part["after"].to_numpy()})
        by_service = per[(per["kind"] == k) & per["service"].isin(comparable)].set_index("service")
        b, a = same_mix(by_service["before"], mix), same_mix(by_service["after"], mix)
        table_rows.append({"marked": k, "requests": len(part), "_group": groups.add("again_at_the_spot", k, part.index.to_numpy(), {"before": part["before"], "after": part["after"]}),
                           "_before": int(part["before"].sum()) if not np.isnan(shares["before"]) else np.nan, "reported_in_the_14_days_before": shares["before"],
                           "_after": int(part["after"].sum()) if not np.isnan(shares["after"]) else np.nan, "reported_in_the_14_days_after": shares["after"],
                           "before_on_the_same_services": round(b, 3), "after_on_the_same_services": round(a, 3), "after_over_before": round(a / b, 2)})
    again = pd.DataFrame(table_rows)
    # an interval for the difference of the two ratios, by drawing weeks of closing again
    week = pd.Series(np.floor(np.where(np.isfinite(closed[inside.index]), closed[inside.index], 0) / 7.0).astype(int), index=inside.index)
    rng, draws = np.random.default_rng(0), []
    tables = {w: part for w, part in inside.assign(week=week).groupby("week")}
    weeks = sorted(tables)
    sums = {w: part.groupby(["service", "kind"]).agg(n=("after", "size"), b=("before", "sum"), a=("after", "sum")) for w, part in tables.items()}
    for _ in range(1000):
        total = pd.concat([sums[w] for w in rng.choice(weeks, len(weeks))]).groupby(level=[0, 1]).sum()
        ratio = {}
        for k in KINDS:
            t = total.xs(k, level=1)
            t = t[t["n"] > 0]
            ratio[k] = same_mix(t["a"] / t["n"], mix) / max(same_mix(t["b"] / t["n"], mix), 1e-9)
        draws.append(ratio["noted"] - ratio["resolved"])
    low, high = np.percentile(draws, [2.5, 97.5])
    display_again = publish(again, FOLDER, "again_at_the_spot", groups, "requests", {"before": "reported_in_the_14_days_before", "after": "reported_in_the_14_days_after"})
    show(display_again, view_of="closure_meaning/again_at_the_spot.csv", title=f"1. THE SAME SPOT, SAME SERVICE, BEFORE AND AFTER ({len(comparable)} services with {MIN_KIND}+ closures of each kind)")
    say(f"noted minus resolved, after over before: {again['after_over_before'].iloc[1] - again['after_over_before'].iloc[0]:+.2f} (95% interval {low:+.2f} to {high:+.2f})")
    table_rows = []
    for name in comparable:
        for k in KINDS:
            part = inside[(inside["service"] == name) & (inside["kind"] == k)]
            shares = safe_together({"before": part["before"].to_numpy(), "after": part["after"].to_numpy()})
            table_rows.append({"service": name, "marked": k, "_requests": len(part), "_before": int(part["before"].sum()) if not np.isnan(shares["before"]) else np.nan, "reported_in_the_14_days_before": shares["before"],
                               "_after": int(part["after"].sum()) if not np.isnan(shares["after"]) else np.nan, "reported_in_the_14_days_after": shares["after"]})
    ratio = lambda t: t.assign(after_over_before=(pd.to_numeric(t["reported_in_the_14_days_after"], errors="coerce") / pd.to_numeric(t["reported_in_the_14_days_before"], errors="coerce")).round(2))
    show(write(pd.DataFrame(table_rows), FOLDER, "again_by_service", derive=ratio), view_of="closure_meaning/again_by_service.csv", title="THE SAME, SERVICE BY SERVICE")

    # ================================================================ 2. the share marked resolved, as a page would state it
    counted = is_closed & (service != "unknown")
    held, missed, kept_rows = 0, 0, []
    for fold in make_folds():
        start = (cutoff_to_utc(fold.train_cutoff) - pd.Timestamp("2025-01-01", tz="UTC")) / pd.Timedelta(days=1)
        stop = (cutoff_to_utc(fold.test_end) - pd.Timestamp("2025-01-01", tz="UTC")) / pd.Timedelta(days=1)
        past, ahead = counted & (closed < start) & (closed >= start - 7 * BEFORE_WEEKS), counted & (closed >= start) & (closed < stop)
        for name in sorted(set(service[past])):
            a, b = past & (service == name), ahead & (service == name)
            if a.sum() >= MIN_BEFORE and b.sum() >= MIN_AFTER:
                gap = abs(float((kind[a] == "resolved").mean()) - float((kind[b] == "resolved").mean()))
                held += gap <= TOLERANCE; missed += gap > TOLERANCE
                kept_rows.append(gap)
    resolved_share = pd.DataFrame([{"in_the_two_weeks_after": "within 10 points of the share stated", "times": held}, {"in_the_two_weeks_after": "off by more", "times": missed}])
    show(write(resolved_share, FOLDER, "resolved_share"), view_of="closure_meaning/resolved_share.csv", title="2. 'N% WERE MARKED RESOLVED', stated from eight weeks and checked on the next two (one count per service and window)")

    # ================================================================ 3. the record nine months later
    earlier, later = store.load_manifest(EARLIER_IMPORT), store.load_manifest(DEVELOPMENT_SNAPSHOT)
    keys = sorted({e["source_key"] for e in earlier["resources"]} & {e["source_key"] for e in later["resources"]})
    columns = ["case_enquiry_id", "open_dt", "closed_dt", "case_status", "type", "queue", "department"]
    pieces, gone, gone_open, added = [], 0, 0, 0
    for key in keys:
        one, two = (pd.read_csv(store.resource_path(m, key), usecols=columns, dtype="string") for m in (earlier, later))
        merged = one.merge(two, on="case_enquiry_id", how="outer", suffixes=("_a", "_b"), indicator=True)
        gone_open += int(((merged["_merge"] == "left_only") & (merged["case_status_a"].str.lower() != "closed").fillna(True)).sum())
        gone += int((merged["_merge"] == "left_only").sum()); added += int((merged["_merge"] == "right_only").sum())
        both = merged[merged["_merge"] == "both"]
        closed_a, closed_b = pd.to_datetime(both["closed_dt_a"].str.slice(0, 19), errors="coerce"), boston_from_utc(both["closed_dt_b"])
        ended_b = closed_b.notna() & (both["case_status_b"].str.lower() == "closed") & (closed_b < FINAL_HOLDOUT_START)
        text = lambda column: both[column].fillna("").str.strip().str.lower().str.rstrip("_ ")     # some department codes lost a trailing mark between the copies
        pieces.append(pd.DataFrame({
            "closed_in_march": (closed_a.notna() & (both["case_status_a"].str.lower() == "closed")).to_numpy(), "closed_later": ended_b.to_numpy(),
            "closing_time": ((closed_a - closed_b).abs() > pd.Timedelta(minutes=1)).to_numpy(), "type": (text("type_a") != text("type_b")).to_numpy(),
            "queue": (text("queue_a") != text("queue_b")).to_numpy(), "department": (text("department_a") != text("department_b")).to_numpy()}))
        del one, two, merged, both
    every = pd.concat(pieces, ignore_index=True)
    was_closed, was_open = every[every["closed_in_march"]], every[~every["closed_in_march"]]
    n = len(every)
    table_rows = [
        {"what": "cases in both copies", "cases": n, "of": "", "_of": n, "share": np.nan},
        {"what": "in the March copy and gone by December", "cases": gone, "of": "cases in the March copy", "_of": n + gone, "share": gone / (n + gone)},
        {"what": "gone by December, and still open in March", "cases": gone_open, "of": "cases gone by December", "_of": gone, "share": gone_open / gone},
        {"what": "in the December copy and not in the March one", "cases": added, "of": "cases in the December copy", "_of": n + added, "share": added / (n + added)},
        {"what": "closed in March, not closed in December", "cases": int((~was_closed["closed_later"]).sum()), "of": "cases closed in March", "_of": len(was_closed), "share": float((~was_closed["closed_later"]).mean())},
        {"what": "closed in both, closing time changed by more than a minute", "cases": int((was_closed["closed_later"] & was_closed["closing_time"]).sum()), "of": "cases closed in March", "_of": len(was_closed),
         "share": float((was_closed["closed_later"] & was_closed["closing_time"]).mean())},
        {"what": "closed in March, type changed", "cases": int(was_closed["type"].sum()), "of": "cases closed in March", "_of": len(was_closed), "share": float(was_closed["type"].mean())},
        {"what": "closed in March, team queue changed", "cases": int(was_closed["queue"].sum()), "of": "cases closed in March", "_of": len(was_closed), "share": float(was_closed["queue"].mean())},
        {"what": "closed in March, department changed", "cases": int(was_closed["department"].sum()), "of": "cases closed in March", "_of": len(was_closed), "share": float(was_closed["department"].mean())}]
    records = pd.DataFrame(table_rows)
    show(write(records, FOLDER, "records_later"), view_of="closure_meaning/records_later.csv", title="3. LEGACY CASES OF 2015 TO 2024, MARCH 2026 AGAINST DECEMBER 2026", na_rep="")
    table_rows = []
    for label, mask in (("all of them", np.ones(len(was_open), dtype=bool)), ("team queue changed", was_open["queue"].to_numpy()), ("team queue the same", ~was_open["queue"].to_numpy())):
        part = was_open[mask]
        shares = safe_together({"closed": part["closed_later"].to_numpy(), "type": part["type"].to_numpy()})
        table_rows.append({"still_open_in_march": label, "cases": len(part), "_closed": int(part["closed_later"].sum()) if not np.isnan(shares["closed"]) else np.nan, "closed_by_22_november": shares["closed"],
                           "_type": int(part["type"].sum()) if not np.isnan(shares["type"]) else np.nan, "type_changed": shares["type"]})
    open_then = pd.DataFrame(table_rows)
    show(write(open_then, FOLDER, "still_open_in_march"), view_of="closure_meaning/still_open_in_march.csv", title="LEGACY CASES STILL OPEN IN MARCH 2026")

    left_over = groups.problems()
    if left_over:
        raise SmallGroupFound(f"{len(left_over)} small group(s) can be worked out by combining tables, the first: {left_over[0]}")
    record_run("closure_meaning", snapshot, {"within_metres": WITHIN_METRES, "window_days": WINDOW_DAYS, "min_kind": MIN_KIND, "tolerance": TOLERANCE, "earlier_legacy_import": EARLIER_IMPORT},
               {"services_compared": len(comparable), "after_over_before": {k: float(v) for k, v in zip(KINDS, again["after_over_before"])}, "noted_minus_resolved_low": round(float(low), 2), "noted_minus_resolved_high": round(float(high), 2),
                "resolved_share_held": int(held), "resolved_share_checks": int(held + missed), "legacy_cases_in_both_copies": int(n)}, clock.time() - started)
    say(f"\ntables in {FOLDER.relative_to(ROOT).as_posix()}; {clock.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
