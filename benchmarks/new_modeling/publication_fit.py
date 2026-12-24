"""M3 training inputs. Wall time for the calendar, elapsed time for events and age.

The reconstruction assumes a daily publication, not a log of the City's deliveries.
No case number, linkage field, free text or post-filing routing field is projected.
"""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

from b311.asof import as_of, cutoff_to_utc
from b311.clock import local_to_utc
from b311.config import HORIZON_DAYS
from b311.features import (_build_level, SHRINKAGE_CASES, StateTable, build_features, calendar_features,
                           daily_cutoffs, information_cutoff)
from b311.models import HazardGBM
from b311.pooled import LEGACY_FLAG, MAPPINGS_DIR
from b311.target import BIN_EDGES_DAYS, outcome_frame
from benchmarks.new_modeling import maturity_data as source
from benchmarks.new_modeling.clock_blend import Q_HOURS
from benchmarks.new_modeling.maturity_replay import require

START = pd.Timestamp("2023-01-01")
GBM_ROUNDS = 400
SEED = 42


def training_cutoff(start: pd.Timestamp) -> pd.Timestamp:
    require(start == start.normalize() and start < source.END, "Invalid fold start")
    return information_cutoff(pd.Series([start])).iloc[0]


def load_legacy(latest):
    """A projected view for service reliability and model training, re-censored in each fold."""
    root = source.DEFAULT_DATA
    folder = root / "normalized" / source.BUILD
    manifest = source._metadata(root / "snapshots" / "runs" / source.SNAPSHOT / "manifest.json", source.MANIFEST_SHA)
    report = source._metadata(folder / "build_report.json", source.REPORT_SHA)
    source._check_metadata(manifest, report)
    require(latest < source.END, "Invalid training cutoff")
    table = folder / "cases.parquet"
    stamp = table.stat()
    with table.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == source.TABLE_SHA, "Unknown study input")
    f = ds.field
    stop = pa.scalar(latest, type=source.WALL)
    utc_stop = pa.scalar(cutoff_to_utc(latest), type=source.UTC)
    where = ((f("source_system") == "legacy") & (f("opened_at") >= pa.scalar(pd.Timestamp("2021-01-01"), type=source.WALL))
             & (f("opened_at") < stop) & (f("opened_at_utc") < utc_stop))
    visible = (f("is_closed") & f("closed_at").is_valid() & f("closed_at_utc").is_valid()
               & (f("closed_at") < stop) & (f("closed_at_utc") < utc_stop))
    projection = {
        "service_raw": f("service_raw").cast(pa.string()), "neighborhood": f("neighborhood").cast(pa.string()),
        "opened_at": f("opened_at"), "opened_at_utc": f("opened_at_utc"), "is_closed": visible,
        "closed_at": pc.if_else(visible, f("closed_at"), pa.scalar(None, type=source.WALL)),
        "closed_at_utc": pc.if_else(visible, f("closed_at_utc"), pa.scalar(None, type=source.UTC)),
        "closure_class": pc.if_else(visible, f("closure_class").cast(pa.string()), pa.scalar(source.NOT_CLOSED)),
        "file_last_event_at": pc.if_else(f("file_last_event_at") < stop, f("file_last_event_at"), stop),
    }
    scan = ds.dataset(table, format="parquet").scanner(filter=where, columns=projection, use_threads=False,
                                                       batch_size=65536, batch_readahead=1, fragment_readahead=1)
    frame = scan.to_table().replace_schema_metadata(None).to_pandas(ignore_metadata=True, use_threads=False)
    changed = table.stat()
    require((stamp.st_size, stamp.st_mtime_ns, stamp.st_ino) == (changed.st_size, changed.st_mtime_ns, changed.st_ino),
            "Legacy input changed")
    require(not frame.empty and frame.opened_at.lt(latest).all() and frame.opened_at_utc.lt(cutoff_to_utc(latest)).all()
            and frame.file_last_event_at.le(latest).all() and frame.is_closed.notna().all()
            and frame.loc[frame.is_closed, "closed_at_utc"].lt(cutoff_to_utc(latest)).all(),
            "Legacy cutoff failed")
    for key in ("service_raw", "neighborhood", "closure_class"):
        frame[key] = frame[key].astype("category")
    return frame


def unreliable(legacy: pd.DataFrame, until, min_cases=30) -> dict:
    """Detect three *consecutive* bad months after all their 60-day outcomes are knowable."""
    month = legacy.opened_at.dt.to_period("M")
    last = cutoff_to_utc(until) - pd.Timedelta(days=60)
    end_of_month = local_to_utc((month + 1).dt.start_time)
    eligible = end_of_month.le(last)
    if "file_last_event_at" in legacy:
        eligible &= end_of_month.le(local_to_utc(legacy.file_last_event_at) - pd.Timedelta(days=60))
    age = legacy.closed_at_utc - legacy.opened_at_utc
    normal = legacy.is_closed & age.between(pd.Timedelta(0), pd.Timedelta(days=60)) & (legacy.closed_at_utc < cutoff_to_utc(until))
    groups = pd.DataFrame({"name": legacy.service_raw.astype("object"), "month": month, "bad": ~normal})[eligible]
    monthly = groups.groupby(["name", "month"]).bad.agg(["size", "mean"])
    monthly = monthly[monthly["size"] >= min_cases]
    dropped = {}
    for key, group in monthly.groupby(level=0):
        values = group.droplevel(0)["mean"].sort_index()
        before = values[(values.index >= pd.Period("2021-01")) & (values.index <= pd.Period("2023-12"))]
        if len(before) < 6:
            continue
        base = before.median()
        bad = values[(values.index >= pd.Period("2024-01")) & (values > max(2 * base, base + .10))]
        dates = set(bad.index)
        for m in bad.index:
            if m + 1 in dates and m + 2 in dates:
                dropped[key] = m.start_time
                break
    return dropped


def migrations(current: pd.DataFrame) -> dict:
    starts = {}
    for key, group in current.groupby("service_raw", observed=True):
        weeks = group.set_index("opened_at").resample("W-SUN").size()
        steady = weeks[weeks >= 10]
        if len(steady):
            starts[key] = max(steady.index[0] - pd.Timedelta(days=6), group.opened_at.min().normalize())
    return starts


def state(cases: pd.DataFrame, until) -> StateTable:
    """Index the same daily state on the UTC timeline then restore Boston cutoff labels."""
    require(cases.opened_at.lt(until).all() and cases.closed_at.dropna().lt(until).all(), "Uncensored state input")
    local = daily_cutoffs(cases.opened_at.min() - pd.Timedelta(days=1), until)
    local = local[local <= until]
    utc = pd.DatetimeIndex(local_to_utc(pd.Series(local))).tz_localize(None)
    elapsed = cases[["service_raw", "neighborhood"]].copy()
    elapsed["opened_at"] = cases.opened_at_utc.dt.tz_localize(None)
    elapsed["closed_at"] = cases.closed_at_utc.dt.tz_localize(None)
    outcomes = outcome_frame(cases, until)
    names = ("service_raw", "neighborhood")
    overall = _build_level(elapsed, outcomes, None, utc, HORIZON_DAYS).drop(columns="key").set_index("cutoff")
    levels = [_build_level(elapsed, outcomes, name, utc, HORIZON_DAYS) for name in names]
    for h in HORIZON_DAYS:
        n = overall[f"n_{h}d"]
        overall[f"rate_{h}d"] = overall[f"k_{h}d"] / n.where(n > 0)
    for name, level in zip(names, levels):
        prior = overall.reindex(level.cutoff)
        # A first opening exactly at the cutoff remains unobserved.
        level.loc[level.history_days == 0, "history_days"] = np.nan
        for h in HORIZON_DAYS:
            n = level[f"n_{h}d"].to_numpy()
            k = level[f"k_{h}d"].to_numpy()
            base = prior[f"rate_{h}d"].to_numpy()
            rate = (k + SHRINKAGE_CASES * base) / (n + SHRINKAGE_CASES)
            level[f"rate_{h}d"] = np.where(np.isnan(base), np.where(n > 0, k / np.maximum(n, 1), np.nan), rate)
        if name == "neighborhood":
            # A key that will first be seen later must look like a missing lookup today.
            measures = [column for column in level if column not in {"key", "cutoff"}]
            level.loc[level.history_days.isna(), measures] = np.nan
        level["cutoff"] = level.cutoff.map(dict(zip(utc, local)))
    overall.index = local.rename("cutoff")
    service, hood = [level.set_index(["cutoff", "key"]).sort_index() for level in levels]
    return StateTable(local, service, hood, overall, until)


def observed_features(cases, table, late=0):
    """No status or duration of the current request enters the feature vector."""
    require(late in (0, 1), "Unsupported lag")
    requests = cases[["service_raw", "neighborhood", "opened_at"]].rename(columns={"service_raw": "service"}).reset_index(drop=True)
    moments = requests.opened_at.copy()
    if late:
        requests["opened_at"] -= pd.Timedelta(days=late)
    times = information_cutoff(requests.opened_at)
    require(times.le(table.latest_valid_cutoff()).all() and times.ge(table.cutoffs.min()).all(), "Cutoff absent from state")
    features = build_features(requests, table)
    if late:
        calendar = calendar_features(moments)
        features[calendar.columns] = calendar
    ages = (local_to_utc(moments) - local_to_utc(times)).dt.total_seconds() / 3600
    require(ages.gt(0).all(), "Forecast before publication")
    features["state_age_hours"] = ages
    return features


def legacy_inputs(legacy, current, until):
    """Use only evidence visible in this training fold for the migration and recording stops."""
    earlier = as_of(legacy, until).reset_index(drop=True)
    broken = unreliable(earlier, until)
    switches = migrations(current)
    mapping = pd.read_csv(MAPPINGS_DIR / "service_legacy_to_new.csv", dtype=str, keep_default_na=False)
    mapping = mapping[mapping.confidence.isin(["high", "medium"])]
    lookup = dict(zip(mapping.legacy_type, mapping.new_service))
    old = earlier[earlier.opened_at >= START - pd.Timedelta(days=120)].reset_index(drop=True)
    raw = old.service_raw.astype("object")
    old["service_raw"] = raw.map(lookup)
    stops = pd.concat([pd.to_datetime(old.service_raw.map(switches)), pd.to_datetime(raw.map(broken)),
                       old.file_last_event_at], axis=1).min(axis=1)
    mapped = old.service_raw.notna()
    history = old[mapped].reset_index(drop=True)
    last = stops[mapped].reset_index(drop=True)
    use = (history.opened_at >= START) & (history.opened_at < last)
    features = observed_features(history, state(history, until))
    y = outcome_frame(history[use], last[use]).reset_index(drop=True)
    return features.loc[use].reset_index(drop=True), y


def fit(current, legacy, all_features, until, threads=10, rounds=GBM_ROUNDS):
    """One model shared by every treatment in a fold."""
    now = as_of(current, until).reset_index(drop=True)
    require(len(now) > 0 and now.opened_at.equals(current.opened_at.iloc[:len(now)].reset_index(drop=True)),
            "Current opening order changed")
    old_x, old_y = legacy_inputs(legacy, now, until)
    x = pd.concat([all_features.iloc[:len(now)].assign(**{LEGACY_FLAG: 0.0}), old_x.assign(**{LEGACY_FLAG: 1.0})],
                  ignore_index=True)
    y = pd.concat([outcome_frame(now, until), old_y], ignore_index=True)
    require(len(x) == len(y) and y.follow_up_days.ge(0).all(), "Training row alignment failed")
    trees = HazardGBM(n_rounds=rounds, seed=SEED, params={"num_threads": threads, "deterministic": True,
                                                          "force_col_wise": True}).fit(x, y)
    return trees


def four_horizons(trees, x):
    cols = [BIN_EDGES_DAYS.index(h / 24) for h in Q_HOURS]
    return trees.predict_cif(x.assign(**{LEGACY_FLAG: 0.0}))[:, cols]
