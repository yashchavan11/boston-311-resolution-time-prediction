"""Does the weather change how fast cases close?

Rain is the obvious operating condition for outdoor work: paint and
patching need a dry surface, a storm brings down branches and fills the
queue. The question here is whether that shows up in how cases close
once the forecast already knows the service and how the service has
been running lately.

The same cheap test as every other idea in ``operations.py``: one more
split of the counting curve, against the same curve without it.

What is tried
-------------
wet yesterday        A tenth of an inch of rain or more on the calendar day before the request.
                     Known when the request is filed, from any live weather observation.
wet next day         The same amount on the day of the request or the day after. This is NOT known
(oracle)             at filing. It stands for a perfect one-day forecast, and is here as a ceiling:
                     a real forecast can only do worse.
wet week ahead       How many of the seven days from the request's day on had that much rain:
(oracle)             none or one, two or three, four or more. A perfect one-week forecast.

If the two ceilings add nothing, no forecast feed is worth building. If they add something, the
first split says how much of it a resident-facing page could have today.

The source
----------
NOAA's daily summaries for Boston Logan Airport (station USW00014739), from the documented
public Access Data Service, with no key. One call fetches every day needed. The file is kept
outside Git with its checksum in a manifest. A day the file does not have gets its own class
"unknown", so a gap in the source can never pass for a dry day.

The scored months are August to November: rain, no snow and no frost. The new system was open
through last winter at about a thousand requests a month, too few and too early to be scored, so
nothing here speaks for winter.

Tables in reports/request_signals/weather/
------------------------------------------
days.csv               how many development days fall in each class
splits.csv             every split, question and population
splits_by_service.csv  the same for each service with 500 or more supportable requests

Run:  python benchmarks/request_signals/weather.py fetch     (one call to NOAA)
      python benchmarks/request_signals/weather.py           (the study)
"""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from benchmarks.request_signals import common
from benchmarks.request_signals.common import REFERENCE

FOLDER = common.REPORTS / "weather"
STORE = common.OUTPUTS / "weather"
STATION = "USW00014739"       # Boston Logan International Airport
SERVICE = "https://www.ncei.noaa.gov/access/services/data/v1"
WET_INCHES = 0.10             # a tenth of an inch in a day: enough to stop painting and patching
UNKNOWN = -1
QUESTIONS = (("primary", None), ("8 hours", 8 / 24), ("1 day", 1.0), ("7 days", 7.0))


def fetch(start: str, end: str) -> Path:
    """One call to NOAA's documented data service for the station's daily summaries. Returns the file written."""
    import httpx

    STORE.mkdir(parents=True, exist_ok=True)
    params = {"dataset": "daily-summaries", "stations": STATION, "startDate": start, "endDate": end, "dataTypes": "PRCP,TMAX,TMIN,SNOW,AWND",
              "format": "csv", "units": "standard", "includeStationName": "false"}
    response = httpx.get(SERVICE, params=params, timeout=90.0, headers={"User-Agent": "open-data-research-client/1.0"})
    response.raise_for_status()
    target = STORE / "logan_daily.csv"
    target.write_bytes(response.content)
    entry = {"fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "station": STATION, "start": start, "end": end,
             "bytes": len(response.content), "sha256": hashlib.sha256(response.content).hexdigest()}
    with open(STORE / "manifest.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    return target


def load_daily(path: Path = None) -> pd.Series:
    """Rain in inches by calendar day. A day missing from the file, or with no reading, is absent from the result."""
    frame = pd.read_csv(path or STORE / "logan_daily.csv")
    rain = pd.to_numeric(frame["PRCP"], errors="coerce")
    days = pd.to_datetime(frame["DATE"]).dt.normalize()
    out = pd.Series(rain.to_numpy(), index=pd.DatetimeIndex(days)).dropna()
    return out[~out.index.duplicated(keep="last")].sort_index()


def _rain_on(rain: pd.Series, days: pd.DatetimeIndex, shift: int) -> np.ndarray:
    """Rain on each request's day moved by ``shift`` days. NaN where the source has no reading for that day."""
    return rain.reindex(days + pd.Timedelta(days=shift)).to_numpy(dtype="float64")


def wet_yesterday(rain: pd.Series, opened) -> np.ndarray:
    """1 if the calendar day before the request had ``WET_INCHES`` of rain or more, 0 if less, UNKNOWN with no reading.

    Only the day before is read. Nothing from the day of the request or later can change the answer.
    """
    days = pd.DatetimeIndex(pd.to_datetime(opened)).normalize()
    before = _rain_on(rain, days, -1)
    return np.where(np.isnan(before), UNKNOWN, (before >= WET_INCHES).astype("int64"))


def wet_next_day(rain: pd.Series, opened) -> np.ndarray:
    """ORACLE. 1 if the day of the request or the day after had ``WET_INCHES`` or more. Not known at filing."""
    days = pd.DatetimeIndex(pd.to_datetime(opened)).normalize()
    today, tomorrow = _rain_on(rain, days, 0), _rain_on(rain, days, 1)
    unknown = np.isnan(today) | np.isnan(tomorrow)
    return np.where(unknown, UNKNOWN, ((np.nan_to_num(today) >= WET_INCHES) | (np.nan_to_num(tomorrow) >= WET_INCHES)).astype("int64"))


def wet_week_ahead(rain: pd.Series, opened) -> np.ndarray:
    """ORACLE. Wet days among the seven from the request's day on: 0 for none or one, 1 for two or three, 2 for four or more."""
    days = pd.DatetimeIndex(pd.to_datetime(opened)).normalize()
    readings = np.stack([_rain_on(rain, days, shift) for shift in range(7)])
    unknown = np.isnan(readings).any(axis=0)
    count = (np.nan_to_num(readings) >= WET_INCHES).sum(axis=0)
    return np.where(unknown, UNKNOWN, np.digitize(count, [2, 4]).astype("int64"))


def as_level(name: str, code: np.ndarray, classes: int):
    """A split for the counting replay. The unknown class takes the last code, so it is counted on its own."""
    from benchmarks.request_signals.counting import Level

    return Level(name, np.where(code == UNKNOWN, classes, code).astype("int64"), classes + 1)


def main() -> int:
    from benchmarks.request_signals.baselines import current_mix_weights, supportable_status
    from benchmarks.request_signals.counting import Replay, brier_at, primary_loss

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    prep = common.load_new_system(log=lambda m: print(m, flush=True))
    stored = common.stored_forecasts("e4_strategies", [REFERENCE])
    rows = stored[REFERENCE].index.to_numpy()
    cases = prep.cases
    opened_all = cases["opened_at"]
    opened = opened_all.iloc[rows].reset_index(drop=True)
    service = cases["service_raw"].astype("object").fillna("unknown").iloc[rows].to_numpy()
    supportable = supportable_status(prep)[rows] == "supported"
    rain = load_daily()
    print(f"weather: {len(rain)} days with a reading, {rain.index.min().date()} to {rain.index.max().date()}", flush=True)

    codes = {"wet yesterday": (wet_yesterday(rain, opened_all), 2),
             "wet next day (oracle, not known at filing)": (wet_next_day(rain, opened_all), 2),
             "wet week ahead (oracle, not known at filing)": (wet_week_ahead(rain, opened_all), 3)}
    development_days = pd.DatetimeIndex(opened).normalize()
    day_rows = []
    for name, (code, classes) in codes.items():
        per_day = pd.Series(code[rows], index=development_days).groupby(level=0).first()
        for value, count in per_day.value_counts().sort_index().items():
            day_rows.append({"split": name, "class": "unknown" if value == UNKNOWN else int(value), "development_days": int(count),
                             "requests": int((code[rows] == value).sum())})
    days_table = pd.DataFrame(day_rows)
    common.write(days_table, FOLDER, "days")
    print(days_table.to_string(index=False), flush=True)

    replay = Replay(prep, rows)
    kind, part = replay.day_kind_level(), replay.part_of_day_level()
    hood = replay.column_level("neighborhood", cases["neighborhood"])
    base = {"primary": replay.nested([], recent_half_life=28.0, recent_strength=200.0), "short": replay.nested([kind, part, hood])}
    with_split = {}
    for name, (code, classes) in codes.items():
        t = time.time()
        level = as_level(name, code, classes)
        with_split[name] = {"primary": replay.nested([level], recent_half_life=28.0, recent_strength=200.0),
                            "short": replay.nested([level, kind, part, hood])}
        print(f"  {name:48s} replayed in {time.time() - t:5.1f} s", flush=True)

    def losses(curves: dict, horizon) -> np.ndarray:
        if horizon is None:
            return primary_loss(curves["primary"], prep, rows)
        return brier_at(curves["short" if horizon < 1 else "primary"], prep, rows, horizon)

    split_rows, service_rows = [], []
    for label, horizon in QUESTIONS:
        lb = losses(base, horizon)
        known = ~np.isnan(lb) & supportable
        weights, _ = current_mix_weights(service, opened, supportable, known)
        for name, curves in with_split.items():
            la = losses(curves, horizon)
            for population, mask, w in (("supportable", known, np.ones(len(rows))), ("current mix", known & (weights > 0), weights)):
                out = common.paired_weighted(la[mask], lb[mask], w[mask], opened[mask])
                split_rows.append({"split": name, "question": label, "population": population, "requests": int(mask.sum()), "without": out["reference"],
                                   "difference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
            for svc, count in pd.Series(service[known]).value_counts().items():
                if count < 500:
                    continue
                m = known & (service == svc)
                out = common.paired_weighted(la[m], lb[m], np.ones(int(m.sum())), opened[m])
                service_rows.append({"split": name, "question": label, "service": svc, "requests": int(count), "without": out["reference"],
                                     "difference_pct": out["difference_pct"], "ci_low_pct": out["ci_low_pct"], "ci_high_pct": out["ci_high_pct"]})
    split_table, service_table = pd.DataFrame(split_rows), pd.DataFrame(service_rows)
    common.write(split_table, FOLDER, "splits")
    common.write(service_table, FOLDER, "splits_by_service")
    print(split_table.round(3).to_string(index=False), flush=True)
    for name in with_split:
        view = service_table[service_table["split"] == name].pivot(index="service", columns="question", values="difference_pct")
        low = service_table[(service_table["split"] == name) & (service_table["question"] == "primary")].set_index("service")[["requests", "ci_low_pct", "ci_high_pct"]]
        print(f"\n{name}: % against the same curve without the split, by service")
        print(view[["8 hours", "1 day", "7 days", "primary"]].join(low).sort_values("primary").round(2).to_string(), flush=True)

    best = split_table[(split_table["question"] == "primary") & (split_table["population"] == "current mix")].set_index("split")["difference_pct"].to_dict()
    common.record_run("weather", prep.snapshot, {"splits": list(with_split), "station": STATION, "wet_inches": WET_INCHES,
                                                 "base_primary": "service_recent", "base_short": "day_kind_part_neighborhood"},
                      {"primary_current_mix_pct": best}, time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fetch":
        # From a week before the new system's first request to a week after the last development request, for the week-ahead ceiling.
        first = sys.argv[2] if len(sys.argv) > 2 else "2025-07-25"
        last = sys.argv[3] if len(sys.argv) > 3 else "2026-11-30"
        print(fetch(first, last))
        raise SystemExit(0)
    raise SystemExit(main())
