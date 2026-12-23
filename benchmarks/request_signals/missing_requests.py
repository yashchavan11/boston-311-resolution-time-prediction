"""Which requests does each source leave out, and does that flatter the closing shares?

The product counts closing shares from the City's daily file. The field
audit found that the file and the City's second interface, Open311, do
not hold the same requests. If the requests the file leaves out are more
often the ones that stay open, every share counted from the file is too
high, and so is every probability shown to a resident.

This script uses only what the 14-day sample already holds: for each
request its number, its service, when it was filed, and what Open311
showed on the day of collection (open or closed, and the time of the last
update). It reads no description and fits nothing. It makes no call:
collection is paused (``pause.py``).

Neither source is taken as complete
------------------------------------
file only        in the City's file, not in Open311
Open311 only     in Open311, not in the City's file: the requests the product never sees
both             in both
neither          cannot be seen at all. Case numbers do not settle it: on the sampled days 47% of the numbers
                 between a day's lowest and highest belong to no request in either source, usually more on
                 working days than at weekends (``case_numbers.csv``). Internal records that share the
                 numbering would look like that, and so would requests that neither source shows. Nothing
                 here can tell the two apart, so a gap in the numbering is not counted as a missing request.
                 What unseen requests could do to the shares is shown as a what-if, and a floor for their
                 number is in ``neither_floor.csv``.

What can be known about a request the file leaves out
------------------------------------------------------
Open311 says whether it is closed today and when it was last updated. Three readings of "closed
within h days" follow, from most to least favourable:

optimistic       closed today, so assume it was closed within the horizon
point            closed today and last updated within the horizon: the last update is taken as the closing
pessimistic      assume it was not closed within the horizon

The point reading is checked on the requests that are in both sources, where the file gives the
real answer (``reading_check.csv``). It errs both ways. A request closed in time and touched again
later is read as not closed. A hand-off, which the product counts as not closed, is read as closed.
So there is a fourth reading:

calibrated       each missing request gets the share that the file reports for requests in both sources
                 that look the same in Open311: open today, closed with a last update inside the horizon,
                 or closed with a later last update. Per service where the service has 30 such requests,
                 otherwise over all services. It assumes a missing request behaves like a present one that
                 looks the same, which cannot be checked.

No outcome from the reserved period is used
--------------------------------------------
A request counts for a horizon only if the whole horizon lies before the end of development,
the product's own rule. What Open311 shows today is used only to decide whether the request had
been closed by a moment inside development. The sampled days all lie in development.

Intervals resample the 14 sampled days, 2,000 times. Fourteen days make a coarse interval.

Tables in reports/request_signals/missing_requests/
---------------------------------------------------
overlap.csv                 how many requests each source holds, by service
open_or_closed.csv          of the requests Open311 shows, the share missing from the file, open against closed
open311_only_traits.csv     what distinguishes the requests the file leaves out
open311_only_traits_by_service.csv   the same for the four focus services
file_only.csv               the requests Open311 leaves out, and whether they close differently
reading_check.csv           the point reading against the file's answer, on requests in both sources
closing_share_bounds.csv    closing shares from the file alone, and from both sources under each reading
what_if_neither.csv         how far unseen requests could move the 7-day share
neither_floor.csv           the fewest requests that can be in neither source, by channel, if the two gaps are unrelated
case_numbers.csv            how many case numbers on each sampled day belong to no public request

Run:  python benchmarks/request_signals/missing_requests.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import FINAL_HOLDOUT_START
from b311.target import CLOSED, COMPETING, outcome_frame
from benchmarks.request_signals import common, field_audit

FOLDER = common.REPORTS / "missing_requests"
FOCUS = ("Illegal Graffiti", "Pothole", "Sidewalk Repair", "Litter & Debris")
HORIZONS = (1.0, 3.0, 7.0, 30.0)
BOSTON = "America/New_York"
READINGS = ("pessimistic", "point", "calibrated", "optimistic")
N_RESAMPLES = 2000


def development_end_utc() -> pd.Timestamp:
    """The end of development as a UTC instant. It is midnight in Boston."""
    return pd.Timestamp(FINAL_HOLDOUT_START).tz_localize(BOSTON).tz_convert("UTC").tz_localize(None)


def open311_follow_up_days(requested_utc: pd.Series) -> np.ndarray:
    """How long a request could be watched inside development, from Open311's true UTC filing time."""
    return ((development_end_utc() - pd.to_datetime(requested_utc)).dt.total_seconds() / 86400.0).to_numpy()


def open311_readings(requested_utc: pd.Series, status: pd.Series, updated_utc: pd.Series, horizon_days: float) -> dict:
    """Three readings of "closed within the horizon" from what Open311 shows on the day of collection."""
    age_at_last_update = ((pd.to_datetime(updated_utc) - pd.to_datetime(requested_utc)).dt.total_seconds() / 86400.0).to_numpy()
    closed_today = (status.astype(str) == "closed").to_numpy()
    return {"pessimistic": np.zeros(len(closed_today), dtype=bool),
            "point": closed_today & (age_at_last_update <= horizon_days),
            "optimistic": closed_today.copy()}


def open311_look(requested_utc: pd.Series, status: pd.Series, updated_utc: pd.Series, horizon_days: float) -> np.ndarray:
    """How a request looks in Open311 for one horizon: 0 open today, 1 closed with the last update inside the horizon, 2 closed with a later one."""
    reading = open311_readings(requested_utc, status, updated_utc, horizon_days)
    return np.where(~reading["optimistic"], 0, np.where(reading["point"], 1, 2)).astype("int64")


def calibrated_rates(look: np.ndarray, closed_per_file: np.ndarray, weight: np.ndarray, fallback: np.ndarray = None, minimum: int = 30) -> np.ndarray:
    """For each of the three looks, the share of requests in both sources that the file says were closed within the horizon.

    A look with fewer than ``minimum`` requests takes the ``fallback`` rate (the same thing over all services).
    """
    rates = np.full(3, np.nan)
    for k in range(3):
        m = look == k
        if int(m.sum()) >= minimum or fallback is None:
            rates[k] = weighted_share(closed_per_file[m].astype(float), weight[m]) if m.any() else np.nan
        if np.isnan(rates[k]) and fallback is not None:
            rates[k] = fallback[k]
    return rates


def weighted_share(hit: np.ndarray, weight: np.ndarray) -> float:
    total = float(np.sum(weight))
    return float(np.sum(weight * hit) / total) if total > 0 else float("nan")


def bounds_row(day_f: np.ndarray, w_f: np.ndarray, closed_f: np.ndarray, day_m: np.ndarray, w_m: np.ndarray, closed_m: dict,
               days: np.ndarray, n_resamples: int = N_RESAMPLES, seed: int = 0) -> dict:
    """Closing shares from the file alone and from both sources, with the gap between them.

    ``_f`` arrays are the file's requests (day, weight, closed within the horizon). ``_m`` arrays are the requests
    the file leaves out, with one closed-array per reading. The gap is the file's share minus the share over both,
    in percentage points: positive means the file flatters the service. Its interval resamples whole days.
    """
    out = {"requests_in_file": int(len(day_f)), "requests_missing_from_file": int(len(day_m)),
           "share_missing": float(np.sum(w_m) / max(float(np.sum(w_f) + np.sum(w_m)), 1e-12)),
           "closed_share_file": weighted_share(closed_f, w_f)}
    index = {d: i for i, d in enumerate(days)}
    pos_f = np.array([index[d] for d in day_f], dtype="int64"); pos_m = np.array([index[d] for d in day_m], dtype="int64")
    k = len(days)
    wf = np.bincount(pos_f, weights=w_f, minlength=k); cf = np.bincount(pos_f, weights=w_f * closed_f, minlength=k)
    wm = np.bincount(pos_m, weights=w_m, minlength=k)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_resamples, k))
    for reading in closed_m:
        closed = closed_m[reading].astype(float)
        out[f"closed_share_missing_{reading}"] = weighted_share(closed, w_m)
        cm = np.bincount(pos_m, weights=w_m * closed, minlength=k)
        both = (cf.sum() + cm.sum()) / max(wf.sum() + wm.sum(), 1e-12)
        out[f"closed_share_both_{reading}"] = float(both)
        out[f"gap_points_{reading}"] = 100.0 * (out["closed_share_file"] - float(both))
        with np.errstate(invalid="ignore", divide="ignore"):
            file_r = cf[draws].sum(axis=1) / wf[draws].sum(axis=1)
            both_r = (cf[draws].sum(axis=1) + cm[draws].sum(axis=1)) / (wf[draws].sum(axis=1) + wm[draws].sum(axis=1))
        gaps = 100.0 * (file_r - both_r)
        gaps = gaps[np.isfinite(gaps)]
        low, high = (np.percentile(gaps, [2.5, 97.5]) if len(gaps) else (np.nan, np.nan))
        out[f"gap_low_{reading}"] = float(low); out[f"gap_high_{reading}"] = float(high)
    return out


def what_if_neither(closed_share_both: float, share_unseen: float, unseen_closed_share: float) -> float:
    """The closing share if a further ``share_unseen`` of all requests exists in neither source and closes at ``unseen_closed_share``."""
    return float((1.0 - share_unseen) * closed_share_both + share_unseen * unseen_closed_share)


def in_neither_if_independent(only_first: int, only_second: int, in_both: int) -> float:
    """How many requests two lists both miss, if being left out of one had nothing to do with being left out of the other.

    The share of the second list's requests that the first list also holds is ``in_both / (in_both + only_second)``.
    If that share holds for the requests the second list misses as well, the first list's ``only_first`` requests stand
    for ``only_first * only_second / in_both`` more that neither list holds (the Lincoln-Petersen estimate of ecology,
    where it is used to count animals caught in two rounds of trapping). It is a floor, not an estimate: the same kind
    of request may well be left out of both, and then more are missing than this says.
    """
    return float(only_first) * float(only_second) / float(in_both) if in_both > 0 else float("nan")


def number_usage(file_numbers: np.ndarray, open311_numbers: np.ndarray) -> dict:
    """How the case numbers between a day's lowest and highest are used. Numbers are counted, never listed."""
    in_file, in_open311 = set(int(x) for x in file_numbers), set(int(x) for x in open311_numbers)
    seen = in_file | in_open311
    if not seen:
        return {"numbers_spanned": 0, "in_file": 0, "in_open311_only": 0, "in_neither": 0, "share_in_neither": float("nan")}
    spanned = max(seen) - min(seen) + 1
    return {"numbers_spanned": int(spanned), "in_file": len(in_file), "in_open311_only": len(in_open311 - in_file),
            "in_neither": int(spanned - len(seen)), "share_in_neither": float((spanned - len(seen)) / spanned)}


def whole_file_numbers(days: list) -> set:
    """Case numbers of new-system requests opened on the given days, from the whole snapshot. Numbers only: no status, no closure."""
    from b311.config import DEVELOPMENT_SNAPSHOT
    from b311.dataset import build_id
    from b311.snapshot import SnapshotStore

    root = common.data_root()
    manifest = SnapshotStore(root / "snapshots").load_manifest(DEVELOPMENT_SNAPSHOT)
    path = root / "normalized" / build_id(manifest) / "cases.parquet"
    if not path.exists():
        path = common.OUTPUTS / "normalized" / build_id(manifest) / "cases.parquet"
    table = pd.read_parquet(path, columns=["case_id", "source_system", "opened_at"])
    table = table[(table["source_system"] == "new_system") & table["opened_at"].dt.strftime("%Y-%m-%d").isin(days)]
    return set(table["case_id"].astype(str))


def main() -> int:
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    started = time.time()
    sample = field_audit.load_sample()
    sample = sample[sample["id_format_ok"] & sample["case_id"].str.startswith("BCS-")].drop_duplicates("case_id").reset_index(drop=True)
    days = sorted(sample["sample_day"].unique())
    design = field_audit.sample_days().set_index("day")
    dev = common.load_development(log=lambda m: print(m, flush=True))
    new = dev[dev["source_system"] == "new_system"]
    opening_day = new["opened_at"].dt.strftime("%Y-%m-%d")
    city = new[opening_day.isin(days)].copy()
    city["sample_day"] = opening_day[opening_day.isin(days)]
    city["weight"] = city["sample_day"].map(design["weight"]).astype("float64")
    city = city.reset_index(drop=True)
    outcomes = outcome_frame(city, FINAL_HOLDOUT_START).reset_index(drop=True)
    snapshot = common.snapshot_of(dev)
    services_in_file = set(new["service_raw"].astype("object").fillna("unknown"))          # every service name the development file uses, on any day
    del dev, new

    city["case_id"] = city["case_id"].astype(str)
    city_ids = city["case_id"]
    in_whole_file = whole_file_numbers(days)
    o_in_file = sample["case_id"].isin(set(city_ids)).to_numpy()
    o_in_whole = sample["case_id"].isin(in_whole_file).to_numpy()
    c_in_open311 = city_ids.isin(set(sample["case_id"])).to_numpy()
    missing = sample[~o_in_file & ~o_in_whole].reset_index(drop=True)            # in Open311, in no version of the file read so far
    totals = pd.DataFrame([{"sampled_days": len(days), "in_file": len(city), "in_open311": len(sample), "in_both": int(o_in_file.sum()),
                            "open311_only": len(missing), "file_only": int((~c_in_open311).sum()),
                            "in_the_whole_file_but_not_the_development_view": int((~o_in_file & o_in_whole).sum())}])
    counted = ["in_file", "in_open311", "in_both", "open311_only", "file_only", "in_the_whole_file_but_not_the_development_view"]
    common.show(common.mask_small_counts(totals, {c: [] for c in counted}), counts=counted)
    FOLDER.mkdir(parents=True, exist_ok=True)
    small = common.SMALL_GROUP

    # ------------------------------------------------------------------ 1. who holds what, by service
    service_file = city["service_raw"].astype("object").fillna("unknown")
    service_o = sample["service_name"].astype("object").fillna("unknown")
    rows = []
    names = ["(every service)"] + [s for s, n in pd.concat([service_file, service_o[~o_in_file]]).value_counts().items() if n >= 100]
    for name in names:
        f = np.ones(len(city), dtype=bool) if name == "(every service)" else (service_file == name).to_numpy()
        o = np.ones(len(sample), dtype=bool) if name == "(every service)" else (service_o == name).to_numpy()
        both, only_f, only_o = int((f & c_in_open311).sum()), int((f & ~c_in_open311).sum()), int((o & ~o_in_file & ~o_in_whole).sum())
        rows.append({"service": name, "focus": name in FOCUS, "in_both": both, "file_only": only_f, "open311_only": only_o,
                     "share_of_file_not_in_open311": only_f / max(both + only_f, 1), "share_of_open311_not_in_file": only_o / max(both + only_o, 1)})
    overlap = pd.DataFrame(rows)
    overlap = common.mask_small_counts(overlap.round(4), {"file_only": ["share_of_file_not_in_open311"], "open311_only": ["share_of_open311_not_in_file"]})
    common.write(overlap, FOLDER, "overlap", counts=["in_both", "file_only", "open311_only"])
    common.show(overlap, counts=["in_both", "file_only", "open311_only"])

    # ------------------------------------------------------------------ 2. are open requests missing more often?
    absent = (~o_in_file & ~o_in_whole)
    open_today = (sample["post_status"].astype(str) == "open").to_numpy()
    w_o = sample["weight"].to_numpy(dtype=float); day_o = sample["sample_day"].to_numpy()
    rng = np.random.default_rng(0)
    day_index = {d: i for i, d in enumerate(days)}
    pos_o = np.array([day_index[d] for d in day_o])
    draws = rng.integers(0, len(days), size=(N_RESAMPLES, len(days)))
    rows = []
    for name in ["(every service)"] + list(FOCUS):
        m = np.ones(len(sample), dtype=bool) if name == "(every service)" else (service_o == name).to_numpy()
        row = {"service": name, "open311_requests": int(m.sum()), "open_today": int((m & open_today).sum()), "closed_today": int((m & ~open_today).sum())}
        per_day = {}
        for label, part in (("open", m & open_today), ("closed", m & ~open_today)):
            row[f"missing_from_file_if_{label}_today"] = weighted_share(absent[part], w_o[part]) if part.sum() >= small else np.nan
            per_day[label] = (np.bincount(pos_o[part], weights=w_o[part] * absent[part], minlength=len(days)), np.bincount(pos_o[part], weights=w_o[part], minlength=len(days)))
        with np.errstate(invalid="ignore", divide="ignore"):
            diff = (per_day["open"][0][draws].sum(axis=1) / per_day["open"][1][draws].sum(axis=1)
                    - per_day["closed"][0][draws].sum(axis=1) / per_day["closed"][1][draws].sum(axis=1))
        diff = diff[np.isfinite(diff)]
        enough = min((m & open_today).sum(), (m & ~open_today).sum()) >= small
        row["difference_points"] = 100 * (row["missing_from_file_if_open_today"] - row["missing_from_file_if_closed_today"]) if enough else np.nan
        row["difference_low"], row["difference_high"] = (100 * np.percentile(diff, 2.5), 100 * np.percentile(diff, 97.5)) if enough and len(diff) else (np.nan, np.nan)
        row["share_open_today_among_missing"] = weighted_share(open_today[m & absent], w_o[m & absent]) if (m & absent).sum() >= small else np.nan
        row["share_open_today_among_present"] = weighted_share(open_today[m & ~absent], w_o[m & ~absent]) if (m & ~absent).sum() >= small else np.nan
        rows.append(row)
    open_closed = pd.DataFrame(rows)
    open_closed = open_closed.round(4)
    common.write(open_closed, FOLDER, "open_or_closed", counts=["open311_requests", "open_today", "closed_today"])
    common.show(open_closed, counts=["open311_requests", "open_today", "closed_today"])

    # ------------------------------------------------------------------ 3. what distinguishes the requests the file leaves out
    local = pd.to_datetime(sample["requested_utc"]).dt.tz_localize("UTC").dt.tz_convert(BOSTON).dt.tz_localize(None)
    age_last = ((pd.to_datetime(sample["post_updated_utc"]) - pd.to_datetime(sample["requested_utc"])).dt.total_seconds() / 86400.0).to_numpy()
    traits = {
        "has a description (filed in the app)": sample["has_description"].to_numpy(dtype=bool),
        "has a photo stamped at filing": (sample["n_photos_at_filing"].to_numpy() > 0),
        "neither description nor photo (phone-like)": ~sample["has_description"].to_numpy(dtype=bool) & (sample["n_photos_at_filing"].to_numpy() == 0),
        "filed on a weekend": (local.dt.dayofweek >= 5).to_numpy(),
        "filed outside 7 am to 7 pm": ((local.dt.hour < 7) | (local.dt.hour >= 19)).to_numpy(),
        "open today": open_today,
        "closed, last update within an hour of filing": ~open_today & (age_last <= 1 / 24),
        "closed, last update within a day of filing": ~open_today & (age_last <= 1.0),
        "closed, last update more than 30 days after filing": ~open_today & (age_last > 30.0),
        "carries a status note": sample["post_has_status_notes"].to_numpy(dtype=bool),
        "service name the file never uses": ~service_o.isin(services_in_file).to_numpy(),
    }
    rows = []
    for label, flag in traits.items():
        rows.append({"trait": label, "share_among_open311_only": weighted_share(flag[absent], w_o[absent]), "share_among_in_both": weighted_share(flag[~absent], w_o[~absent]),
                     "open311_only_with_trait": int((flag & absent).sum()), "missing_from_file_if_trait": weighted_share(absent[flag], w_o[flag]),
                     "missing_from_file_if_not": weighted_share(absent[~flag], w_o[~flag])})
    trait_table = pd.DataFrame(rows)
    # A trait that fewer than 11 missing requests have: its rate is blank, and so is the rate without the trait, which together with the
    # overall rate would give it back.
    trait_table = common.mask_small_counts(trait_table.round(4), {"open311_only_with_trait": ["share_among_open311_only", "missing_from_file_if_trait", "missing_from_file_if_not"]})
    common.write(trait_table, FOLDER, "open311_only_traits", counts=["open311_only_with_trait"])
    common.show(trait_table, counts=["open311_only_with_trait"])
    rows = []
    for name in FOCUS:
        m = (service_o == name).to_numpy()
        row = {"service": name, "open311_only": int((m & absent).sum()), "in_both": int((m & ~absent).sum())}
        for label in ("open today", "closed, last update within an hour of filing", "closed, last update within a day of filing",
                      "has a description (filed in the app)", "carries a status note"):
            key = label.split(",")[0] if label.startswith("closed") else label
            short = {"open today": "open_today", "closed, last update within an hour of filing": "closed_within_an_hour", "closed, last update within a day of filing": "closed_within_a_day",
                     "has a description (filed in the app)": "has_description", "carries a status note": "has_status_note"}[label]
            flag = traits[label]
            row[f"{short}_open311_only"] = weighted_share(flag[m & absent], w_o[m & absent]) if (m & absent).sum() >= small else np.nan
            row[f"{short}_in_both"] = weighted_share(flag[m & ~absent], w_o[m & ~absent]) if (m & ~absent).sum() >= small else np.nan
        rows.append(row)
    focus_traits = pd.DataFrame(rows)
    shares_missing = [c for c in focus_traits.columns if c.endswith("_open311_only")]
    shares_present = [c for c in focus_traits.columns if c.endswith("_in_both") and c != "in_both"]
    focus_traits = common.mask_small_counts(focus_traits.round(4), {"open311_only": shares_missing, "in_both": shares_present})
    common.write(focus_traits, FOLDER, "open311_only_traits_by_service", counts=["open311_only", "in_both"])
    common.show(focus_traits, counts=["open311_only", "in_both"])

    # ------------------------------------------------------------------ 4. the requests Open311 leaves out
    channel = city["channel_raw"].astype(str).to_numpy()
    state = outcomes["state"].to_numpy(); t = outcomes["time_days"].to_numpy(); follow = outcomes["follow_up_days"].to_numpy()
    w_c = city["weight"].to_numpy(dtype=float)
    rows = []
    for name in ["(every phone request)"] + [s for s, n in service_file[~c_in_open311].value_counts().items() if n >= 30]:
        m = (channel == "Call") if name == "(every phone request)" else ((service_file == name).to_numpy() & (channel == "Call"))
        row = {"service": name, "phone_requests_in_file": int(m.sum()), "not_in_open311": int((m & ~c_in_open311).sum()),
               "share_not_in_open311": weighted_share(~c_in_open311[m], w_c[m])}
        for h in (1.0, 7.0):
            ok = m & (follow >= h)
            closed = (state == CLOSED) & (t <= h)
            a, b = ok & ~c_in_open311, ok & c_in_open311
            row[f"closed_{h:g}d_not_in_open311"] = weighted_share(closed[a], w_c[a]) if a.sum() >= small else np.nan
            row[f"closed_{h:g}d_in_open311"] = weighted_share(closed[b], w_c[b]) if b.sum() >= small else np.nan
        rows.append(row)
    file_only = pd.DataFrame(rows)
    file_only = common.suppress_small(file_only.round(4), "not_in_open311", [c for c in file_only.columns if c.startswith(("share", "closed"))])
    common.write(file_only, FOLDER, "file_only", counts=["phone_requests_in_file", "not_in_open311"])
    common.show(file_only, counts=["phone_requests_in_file", "not_in_open311"])
    by_channel = pd.Series(channel[~c_in_open311]).value_counts().rename_axis("channel").reset_index(name="file_only_requests")
    common.show(common.mask_small_counts(by_channel, {"file_only_requests": []}), counts=["file_only_requests"])

    # ------------------------------------------------------------------ 5. is the point reading right, where the file knows the answer?
    joined = city.assign(state=state, time_days=t, follow_up=follow).merge(
        sample[["case_id", "requested_utc", "post_status", "post_updated_utc"]], on="case_id", how="inner")
    joined_service = joined["service_raw"].astype("object").fillna("unknown").to_numpy()
    rows, rates = [], {}
    for name in ["(every service)"] + list(FOCUS):
        for h in HORIZONS:
            ok = (joined["follow_up"] >= h).to_numpy() & (np.ones(len(joined), dtype=bool) if name == "(every service)" else (joined_service == name))
            part = joined[ok]
            truth = ((part["state"] == CLOSED) & (part["time_days"] <= h)).to_numpy()
            handed_off = ((part["state"] == COMPETING) & (part["time_days"] <= h)).to_numpy()
            reading = open311_readings(part["requested_utc"], part["post_status"], part["post_updated_utc"], h)
            look = open311_look(part["requested_utc"], part["post_status"], part["post_updated_utc"], h)
            w = part["weight"].to_numpy(dtype=float)
            rates[(name, h)] = calibrated_rates(look, truth, w, fallback=rates.get(("(every service)", h)))
            wrong_closed = ~truth & reading["point"]
            rows.append({"service": name, "horizon_days": h, "requests_in_both": int(ok.sum()), "closed_per_file": weighted_share(truth, w),
                         "closed_per_point_reading": weighted_share(reading["point"], w), "closed_per_optimistic_reading": weighted_share(reading["optimistic"], w),
                         "agreement_of_point_reading": weighted_share(reading["point"] == truth, w),
                         "file_closed_but_point_says_no": weighted_share(truth & ~reading["point"], w),
                         "point_says_closed_but_file_does_not": weighted_share(wrong_closed, w),
                         "of_those_a_hand_off_in_the_file": weighted_share(handed_off[wrong_closed], w[wrong_closed]) if wrong_closed.sum() >= small else np.nan,
                         "file_closed_if_open_today": rates[(name, h)][0], "file_closed_if_closed_and_updated_in_time": rates[(name, h)][1],
                         "file_closed_if_closed_and_updated_later": rates[(name, h)][2]})
    check = pd.DataFrame(rows)
    check = check.round(4)
    common.write(check, FOLDER, "reading_check", counts=["requests_in_both"])
    common.show(check, counts=["requests_in_both"])

    # ------------------------------------------------------------------ 6. closing shares from the file, and from both sources
    follow_m = open311_follow_up_days(missing["requested_utc"])
    service_m = missing["service_name"].astype("object").fillna("unknown").to_numpy()
    day_m_all = missing["sample_day"].to_numpy(); w_m_all = missing["weight"].to_numpy(dtype=float)
    day_c = city["sample_day"].to_numpy()
    rows = []
    for name in ["(every service)"] + list(FOCUS):
        f = np.ones(len(city), dtype=bool) if name == "(every service)" else (service_file == name).to_numpy()
        m = np.ones(len(missing), dtype=bool) if name == "(every service)" else (service_m == name)
        for h in HORIZONS:
            fk = f & (follow >= h)
            mk = m & (follow_m >= h)
            closed_f = ((state == CLOSED) & (t <= h))[fk].astype(float)
            readings = open311_readings(missing["requested_utc"][mk], missing["post_status"][mk], missing["post_updated_utc"][mk], h)
            look = open311_look(missing["requested_utc"][mk], missing["post_status"][mk], missing["post_updated_utc"][mk], h)
            readings = {"pessimistic": readings["pessimistic"], "point": readings["point"], "calibrated": rates[(name, h)][look], "optimistic": readings["optimistic"]}
            row = {"service": name, "horizon_days": h}
            row.update(bounds_row(day_c[fk], w_c[fk], closed_f, day_m_all[mk], w_m_all[mk], readings, np.array(days)))
            rows.append(row)
    bounds = pd.DataFrame(rows)
    # With fewer than 11 missing requests nothing about them is written: not their closing share, not the gap, and not the share
    # of requests that are missing, from which their number would follow.
    hide = [c for c in bounds.columns if c.startswith(("closed_share_both", "closed_share_missing", "gap", "share_missing"))]
    published_bounds = common.mask_small_counts(bounds.round(4), {"requests_missing_from_file": hide})
    common.write(published_bounds, FOLDER, "closing_share_bounds", counts=["requests_in_file", "requests_missing_from_file"])
    common.show(published_bounds[["service", "horizon_days", "requests_in_file", "requests_missing_from_file", "share_missing", "closed_share_file",
                                   "closed_share_missing_calibrated", "closed_share_both_calibrated", "gap_points_pessimistic", "gap_points_point",
                                   "gap_points_calibrated", "gap_low_calibrated", "gap_high_calibrated", "gap_points_optimistic"]],
                counts=["requests_in_file", "requests_missing_from_file"])

    # ------------------------------------------------------------------ 7. what if more requests exist in neither source?
    rows = []
    for name in ["(every service)"] + list(FOCUS):
        base = bounds[(bounds["service"] == name) & (bounds["horizon_days"] == 7.0)].iloc[0]
        if base["requests_missing_from_file"] < small:
            continue
        for unseen in (0.01, 0.02, 0.05):
            rows.append({"service": name, "horizon_days": 7.0, "unseen_share_of_all_requests": unseen, "closed_share_file": base["closed_share_file"],
                         "closed_share_both_calibrated": base["closed_share_both_calibrated"],
                         "if_unseen_close_like_the_file": what_if_neither(base["closed_share_both_calibrated"], unseen, base["closed_share_file"]),
                         "if_unseen_close_like_the_missing": what_if_neither(base["closed_share_both_calibrated"], unseen, float(base["closed_share_missing_calibrated"])),
                         "if_unseen_never_close": what_if_neither(base["closed_share_both_calibrated"], unseen, 0.0)})
    what_if = pd.DataFrame(rows)
    common.write(what_if.round(4), FOLDER, "what_if_neither")
    common.show(what_if.round(3))

    # ------------------------------------------------------------------ 7b. a floor for the requests in neither source
    app_like_o = sample["has_description"].to_numpy(dtype=bool) | (sample["n_photos_at_filing"].to_numpy() > 0)
    rows, floors = [], []
    for label, in_file, only_o in (("filed in the app", channel == "BOS311", absent & app_like_o), ("phoned in", channel == "Call", absent & ~app_like_o)):
        both, only_f = int((in_file & c_in_open311).sum()), int((in_file & ~c_in_open311).sum())
        floor = in_neither_if_independent(only_f, int(only_o.sum()), both)
        floors.append(floor)
        rows.append({"requests": label, "in_both": both, "file_only": only_f, "open311_only": int(only_o.sum()), "in_neither_if_independent": floor,
                     "as_share_of_all": floor / max(both + only_f + int(only_o.sum()) + floor, 1e-12)})
    neither = pd.DataFrame(rows)
    neither = common.mask_small_counts(neither.round(4), {"in_both": [], "file_only": ["in_neither_if_independent", "as_share_of_all"],
                                                           "open311_only": ["in_neither_if_independent", "as_share_of_all"]})
    common.write(neither, FOLDER, "neither_floor", counts=["in_both", "file_only", "open311_only"])
    common.show(neither, counts=["in_both", "file_only", "open311_only"])

    # ------------------------------------------------------------------ 8. case numbers: is a gap a missing request?
    number_c = city_ids.str.slice(4).astype("int64").to_numpy(); number_o = sample["case_id"].str.slice(4).astype("int64").to_numpy()
    rows = []
    for d in days:
        usage = number_usage(number_c[day_c == d], number_o[day_o == d])
        # Only the numbers used by either source and the numbers used by neither are written. The requests that Open311 alone
        # holds on one day can be fewer than 11, and with the file's count beside them they would follow by subtraction.
        rows.append({"day": d, "weekday": pd.Timestamp(d).day_name(), "numbers_spanned": usage["numbers_spanned"],
                     "in_either_source": usage["in_file"] + usage["in_open311_only"], "in_neither": usage["in_neither"], "share_in_neither": usage["share_in_neither"]})
    numbers = common.mask_small_counts(pd.DataFrame(rows).round(4), {"in_either_source": ["share_in_neither"], "in_neither": ["share_in_neither"]})
    common.write(numbers, FOLDER, "case_numbers", counts=["in_either_source", "in_neither"])
    common.show(numbers, counts=["in_either_source", "in_neither"])

    seven = published_bounds[(published_bounds["horizon_days"] == 7.0)].set_index("service")          # the masked table: a small group has no figure here either
    summary = {"sampled_days": len(days), "file_requests": int(len(city)), "open311_requests": int(len(sample)), "in_both": int(o_in_file.sum()),
               "open311_only": int(len(missing)), "file_only": int((~c_in_open311).sum()),
               "gap_points_7_days_point": {k: (None if pd.isna(v) else round(float(v), 2)) for k, v in seven["gap_points_point"].items()},
               "gap_points_7_days_calibrated": {k: (None if pd.isna(v) else round(float(v), 2)) for k, v in seven["gap_points_calibrated"].items()},
               "gap_points_7_days_optimistic": {k: (None if pd.isna(v) else round(float(v), 2)) for k, v in seven["gap_points_optimistic"].items()},
               "gap_points_7_days_pessimistic": {k: (None if pd.isna(v) else round(float(v), 2)) for k, v in seven["gap_points_pessimistic"].items()},
               "share_of_case_numbers_in_neither_source": round(float(sum(r["in_neither"] for r in rows) / sum(r["numbers_spanned"] for r in rows)), 3),
               "requests_in_neither_source_if_independent": round(float(sum(floors)), 1)}
    (FOLDER / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    common.record_run("missing_requests", snapshot, {"sample_days": days, "horizons_days": list(HORIZONS), "focus": list(FOCUS), "resamples": N_RESAMPLES},
                      {"gap_points_7_days_calibrated": summary["gap_points_7_days_calibrated"]}, time.time() - started)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
