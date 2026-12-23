"""Does the time of year change how fast the City closes a request, and does a forecast that knows the season beat one that does not?

The new system holds one year, so it cannot answer. The legacy system holds five winters. This study uses the
legacy requests the product itself trusts: mapped to today's services by the product's own mapping, and only up to
the point where each type's recording stays reliable and the service had not yet moved to the new system. Two
counting forecasts are replayed through those years, each as of the morning before the request it answers.

What prompted it
----------------
The City says graffiti removal is paused from mid-November to 1 April (boston.gov, graffiti removal page, read
23 December 2026). The product's reserved period, 23 November to 22 December 2026, lies inside that pause, and
Illegal Graffiti is the service whose forecasts missed the accuracy check there. Nothing in this study touches the
reserved period: every request here was opened before it and belongs to the legacy system.

Rules fixed before the run
--------------------------
1. One window for every service: opened from 15 November to 31 March. It is the City's stated pause for graffiti.
   It is not tuned, and no other window is tried.
2. Two forecasts, both counted as of the morning before each request, by the locked simple recipe (all of a cell's
   history pulled toward its parent, and its last weeks at a half-life of 28 days pulled toward that):
   plain    per service
   season   per service and whether the request was opened inside the window
   At the start of a winter the season forecast already holds what earlier winters showed. The plain one has to
   learn it again from the first weeks.
3. Scored: legacy requests opened from 1 July 2022 on, for which the answers at 1, 3 and 7 days are all on record
   inside the period their type can be trusted. The score is the product's primary score.
4. One declared test: Illegal Graffiti, requests opened inside the window, season against plain, with a 95%
   interval from resampling calendar weeks.
5. Every other service with at least 1,000 scored requests inside the window is reported, with an interval widened
   by Holm's method for the number of such services. Those comparisons are exploratory.

What it cannot say
------------------
Whether the released model would gain. Its trees already see the month and the day of the year, and they were
fitted with legacy requests beside the new ones. This study is about the counting forecast, which is half of the
released blend and the whole of the simple comparator, and which knows nothing about the calendar beyond the
weekday and the hour.

Tables in reports/request_signals/seasons/
------------------------------------------
by_month.csv, scores.csv, by_winter.csv, start_of_window.csv

Run:  python benchmarks/request_signals/seasons.py            (--trial writes private tables under outputs/ and records nothing)
"""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311 import pooled
from b311.config import FINAL_HOLDOUT_START
from b311.features import daily_cutoffs
from b311.target import CLOSED, outcome_frame
from benchmarks.request_signals import common, report_fields
from benchmarks.request_signals.counting import EDGES, Level, Replay, labels_at, primary_loss
from benchmarks.request_signals.prospective import measures

FOLDER = common.REPORTS / "seasons"
HISTORY_START = pd.Timestamp("2021-01-01")
SCORED_FROM = pd.Timestamp("2022-07-01")
WINDOW_OPENS, WINDOW_CLOSES = (11, 15), (3, 31)            # 15 November to 31 March, both included
DECLARED = "Illegal Graffiti"
FAMILY_MIN_ROWS = 1000
TWO_SCALES = dict(recent_half_life=28.0, recent_strength=200.0)
INSIDE, OUTSIDE, ANY = "inside the window", "outside the window", "any time"
WEEK_BANDS = ((0, 2, "weeks 1 and 2"), (2, 4, "weeks 3 and 4"), (4, 8, "weeks 5 to 8"), (8, 99, "week 9 and later"))


def in_window(opened: pd.Series) -> np.ndarray:
    """True for a request opened from 15 November to 31 March, on the Boston calendar."""
    month, day = opened.dt.month.to_numpy(), opened.dt.day.to_numpy()
    return ((month == WINDOW_OPENS[0]) & (day >= WINDOW_OPENS[1])) | (month == 12) | (month <= WINDOW_CLOSES[0])


def winter_of(opened: pd.Series) -> np.ndarray:
    """The winter a window belongs to, named by the year it starts in. Requests of January to March belong to the winter that began the year before."""
    return np.where(opened.dt.month.to_numpy() >= 7, opened.dt.year.to_numpy(), opened.dt.year.to_numpy() - 1)


def period_of(opened: pd.Series) -> np.ndarray:
    """"winter 2023 to 2024" for a request inside a window, and "between the winters, 2024" for one outside."""
    inside, winter, year = in_window(opened), winter_of(opened), opened.dt.year.to_numpy()
    return np.where(inside, [f"winter {w} to {w + 1}" for w in winter], [f"between the winters, {y}" for y in year])


def weeks_into_window(opened: pd.Series) -> np.ndarray:
    """Whole weeks since the window of that winter opened, for requests inside a window. Missing outside."""
    start = pd.to_datetime(pd.DataFrame({"year": winter_of(opened), "month": WINDOW_OPENS[0], "day": WINDOW_OPENS[1]}))
    weeks = ((opened.dt.normalize().to_numpy() - start.to_numpy()) / np.timedelta64(7, "D"))
    return np.where(in_window(opened), np.floor(weeks), np.nan)


def trusted_legacy(dev: pd.DataFrame) -> Tuple[SimpleNamespace, Dict[str, int]]:
    """Legacy requests under today's service names, each watched only as far as its type can be trusted.

    The same three limits the product applies before it lets a legacy request into training: the service had not
    yet started in the new system, the type's closures were still recorded normally, and the file had not ended.
    """
    legacy_all = dev[dev["source_system"] == "legacy"]
    new_cases = dev[dev["source_system"] == "new_system"]
    mapping = pd.read_csv(pooled.MAPPINGS_DIR / "service_legacy_to_new.csv", dtype=str, keep_default_na=False)
    mapping = mapping[mapping["confidence"].isin(["high", "medium"])]
    lookup = dict(zip(mapping["legacy_type"], mapping["new_service"]))
    broken = pooled.unreliable_from(legacy_all)
    starts = pooled.service_start_dates(new_cases, FINAL_HOLDOUT_START)
    legacy_type = legacy_all["service_raw"].astype("object")
    mapped = legacy_type.map(lookup)
    has_service = mapped.notna().to_numpy()
    legacy = legacy_all[has_service].copy()
    legacy_type = legacy_type[has_service]
    legacy["service_raw"] = mapped[has_service].to_numpy()
    limits = pd.concat([pd.to_datetime(legacy["service_raw"].map(starts)), pd.to_datetime(legacy_type.map(broken)), pd.to_datetime(legacy["file_last_event_at"])], axis=1)
    trusted = limits.min(axis=1)
    keep = ((legacy["opened_at"] >= HISTORY_START) & (legacy["opened_at"] < trusted)).to_numpy()
    cases = legacy[keep].reset_index(drop=True)
    trusted = trusted[keep].reset_index(drop=True)
    outcomes = outcome_frame(cases, trusted).reset_index(drop=True)
    left_out = {"legacy_requests": int(len(legacy_all)), "without_a_service_of_today": int((~has_service).sum()), "outside_the_trusted_period": int((~keep).sum())}
    return SimpleNamespace(cases=cases, outcomes=outcomes, features=None, development_end=FINAL_HOLDOUT_START), left_out


def by_month(prep, services) -> pd.DataFrame:
    """Share closed within 7 and within 30 days by the month of opening, for trusted legacy requests since 2021."""
    cases, outcomes = prep.cases, prep.outcomes
    frame = pd.DataFrame({"service": cases["service_raw"].astype("object").to_numpy(), "month_opened": cases["opened_at"].dt.month.to_numpy(),
                          "time": outcomes["time_days"].to_numpy(), "closed": (outcomes["state"].to_numpy() == CLOSED), "follow": outcomes["follow_up_days"].to_numpy()})
    frame = frame[frame["service"].isin(list(services))]
    rows = []
    for (service, month), group in frame.groupby(["service", "month_opened"], sort=True):
        entry = {"service": service, "month_opened": int(month)}
        for days in (7, 30):
            watched = group[group["follow"] >= days]
            entry[f"requests_watched_{days}_days"] = int(len(watched))
            entry[f"closed_within_{days}_days"] = float((watched["closed"] & (watched["time"] <= days)).mean()) if len(watched) else np.nan
        rows.append(entry)
    return pd.DataFrame(rows)


def compare(loss_season: np.ndarray, loss_plain: np.ndarray, opened: pd.Series, mask: np.ndarray) -> Dict[str, float]:
    out = measures.paired(loss_season[mask], loss_plain[mask], opened[mask])
    return {"plain_score": out["comparator_score"], "season_score": out["challenger_score"], "difference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"],
            "ci_high_pct": out["ci_high_pct"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--trial", action="store_true", help="write the tables under outputs/, where Git does not see them, and record no run")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    dev = common.load_development(log=lambda m: print(m, flush=True))
    prep, left_out = trusted_legacy(dev)
    snapshot = common.snapshot_of(dev)
    del dev
    cases, outcomes = prep.cases, prep.outcomes
    opened_all = pd.to_datetime(cases["opened_at"]).reset_index(drop=True)
    print(f"trusted legacy requests since {HISTORY_START:%Y}: {common.count_text(len(cases))}", flush=True)       # safe: a count of hundreds of thousands, through count_text

    watched_a_week = outcomes["follow_up_days"].to_numpy() >= 7.0
    rows = np.flatnonzero((opened_all >= SCORED_FROM).to_numpy() & watched_a_week)
    opened = opened_all.iloc[rows].reset_index(drop=True)
    service = cases["service_raw"].astype("object").iloc[rows].reset_index(drop=True).to_numpy()
    inside = in_window(opened)

    t = time.time()
    mornings = daily_cutoffs(opened.min(), opened.max())
    replay = Replay(prep, rows, mornings)
    plain = replay.nested([], **TWO_SCALES)
    window = Level("opened inside the window", in_window(opened_all).astype("int64"), 2)
    season = replay.nested([window], **TWO_SCALES)
    print(f"two curves replayed over {len(mornings):,} mornings in {time.time() - t:.0f} s", flush=True)            # safe: a count of mornings and a timing

    loss_plain, loss_season = primary_loss(plain, prep, rows), primary_loss(season, prep, rows)
    known = ~np.isnan(loss_plain) & ~np.isnan(loss_season)
    y7 = labels_at(prep, rows, 7.0)
    at7 = EDGES.index(7.0)

    def entry(name: str, when: str, mask: np.ndarray) -> Dict[str, object]:
        mask = mask & known
        out = {"service": name, "opened": when, "rows": int(mask.sum())}
        if mask.sum() >= common.SMALL_GROUP:
            out.update({"closed_within_7_days": float(y7[mask].mean()), "plain_forecast_for_7_days": float(plain[mask, at7].mean()),
                        "season_forecast_for_7_days": float(season[mask, at7].mean()), **compare(loss_season, loss_plain, opened, mask)})
        return out

    # ---- the declared test, and the exploratory family ----------------------------------------------------------------
    counts_inside = pd.Series(service[inside & known]).value_counts()
    family = sorted(name for name, count in counts_inside.items() if count >= FAMILY_MIN_ROWS and name != DECLARED)
    resampled = {name: measures.resampled(loss_season[(service == name) & inside & known], loss_plain[(service == name) & inside & known],
                                          opened[(service == name) & inside & known]) for name in family}
    corrected = measures.holm({name: found[2] for name, found in resampled.items()})
    score_rows = []
    for name in [DECLARED] + family:
        for when, mask in ((INSIDE, inside), (OUTSIDE, ~inside), (ANY, np.ones(len(rows), dtype=bool))):
            row = entry(name, when, (service == name) & mask)
            row["tested"] = "the declared test" if (name == DECLARED and when == INSIDE) else "exploratory, corrected" if (name in family and when == INSIDE) else "reported"
            row["passes"] = "not tested"
            if name in family and when == INSIDE:
                point, reference, _, _ = resampled[name]
                scale = 100.0 / reference if reference else np.nan
                row.update({"corrected_low_pct": corrected[name]["corrected_low"] * scale, "corrected_high_pct": corrected[name]["corrected_high"] * scale,
                            "passes": "yes" if corrected[name]["passes"] else "no"})
            elif name == DECLARED and when == INSIDE:
                row["passes"] = "yes" if row.get("ci_high_pct", np.nan) < 0 else "no"
            score_rows.append(row)
    for when, mask in ((INSIDE, inside), (OUTSIDE, ~inside), (ANY, np.ones(len(rows), dtype=bool))):
        row = entry("every service", when, mask)
        row["tested"] = "reported"; row["passes"] = "not tested"
        score_rows.append(row)
    scores = pd.DataFrame(score_rows)

    # ---- winter by winter, and week by week into the window --------------------------------------------------------------
    period = period_of(opened)
    winter_rows = []
    for name in (DECLARED, "every service"):
        of_service = (service == name) if name != "every service" else np.ones(len(rows), dtype=bool)
        for label in sorted(pd.unique(period)):
            row = entry(name, label, of_service & (period == label))
            row["period"] = row.pop("opened")
            winter_rows.append(row)
    by_winter = pd.DataFrame(winter_rows)

    weeks = weeks_into_window(opened)
    start_rows = []
    for name in (DECLARED, "every service"):
        of_service = (service == name) if name != "every service" else np.ones(len(rows), dtype=bool)
        for low, high, label in WEEK_BANDS:
            row = entry(name, label, of_service & inside & (weeks >= low) & (weeks < high))
            row["weeks_into_the_window"] = row.pop("opened")
            start_rows.append(row)
    start_of_window = pd.DataFrame(start_rows)

    months = by_month(prep, [DECLARED] + family)

    # ---- written under the rule, then shown from what was written ----------------------------------------------------------
    folder = common.OUTPUTS / "seasons_trial" if args.trial else FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    key = lambda name: common.report_name(folder, name)
    put = lambda table, name: common.write(table, folder, name, spec=report_fields.REGISTRY[f"seasons/{name}.csv"])
    scores = put(scores, "scores"); by_winter = put(by_winter, "by_winter"); start_of_window = put(start_of_window, "start_of_window"); months = put(months, "by_month")
    shown = ["service", "opened", "rows", "closed_within_7_days", "plain_forecast_for_7_days", "season_forecast_for_7_days", "plain_score", "season_score", "difference_pct",
             "ci_low_pct", "ci_high_pct", "passes"]
    print("\nthe declared test and the services reported beside it, requests opened inside the window")
    common.show(scores[scores["opened"] == INSIDE][[c for c in shown if c in scores.columns]], view_of=key("scores"))
    print("\nthe same services, requests opened outside the window")
    common.show(scores[scores["opened"] == OUTSIDE][[c for c in shown[:-1] if c in scores.columns]], view_of=key("scores"))
    print("\nwinter by winter"); common.show(by_winter, view_of=key("by_winter"))
    print("\nweek by week into the window"); common.show(start_of_window, view_of=key("start_of_window"))
    print(f"\nshare closed within 7 days by month of opening, {DECLARED}")
    common.show(months[months["service"] == DECLARED], view_of=key("by_month"))

    if args.trial:
        print(f"trial run: its tables are private, in outputs/, and no run is recorded. {time.time() - started:.0f} s")       # safe: a timing
        return 0
    declared = scores[(scores["service"] == DECLARED) & (scores["opened"] == INSIDE)].iloc[0]
    everything = scores[(scores["service"] == "every service") & (scores["opened"] == ANY)].iloc[0]
    number = lambda value: None if pd.isna(pd.to_numeric(value, errors="coerce")) else round(float(value), 4)
    common.record_run("seasons", snapshot,
                      {"window": "15 November to 31 March", "scored_from": str(SCORED_FROM.date()), "history_from": str(HISTORY_START.date()), "declared_test": f"{DECLARED}, {INSIDE}",
                       "family_minimum_rows": FAMILY_MIN_ROWS, "services_in_the_exploratory_family": len(family)},
                      {"scored_requests": int(known.sum()), "declared_difference_pct": number(declared.get("difference_pct")), "declared_ci_low_pct": number(declared.get("ci_low_pct")),
                       "declared_ci_high_pct": number(declared.get("ci_high_pct")), "every_service_any_time_difference_pct": number(everything.get("difference_pct")),
                       "exploratory_services_that_pass": int(sum(1 for name in family if corrected[name]["passes"])),
                       "legacy_requests_left_out": left_out},
                      time.time() - started)
    print(f"done in {time.time() - started:.0f} s")                              # safe: a timing
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
