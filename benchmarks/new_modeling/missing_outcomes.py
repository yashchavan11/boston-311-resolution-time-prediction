"""What the file does not say, and whether it could change what a resident is told.

Requests that never reach the City's file at all were measured by the request-signals research (its section 9). This script looks at three
other gaps. It corrects nothing: it asks how wrong a number could be, and says so.

1. HAND-OFFS (hand_offs.csv, hand_offs_ranking.csv)
   When a request goes to another team or system, its record ends, and what became of the problem is not in the file. The product counts it
   as never closed. The truth lies somewhere between two ends: none of the handed-off requests was dealt with in time, or all of them were.
   Both ends are computed for every service, next to the share that the page would put into words. Would the words change? And does the
   released model still beat the simple methods if every hand-off had counted as closed?

2. CASES THAT LEFT THE LEGACY FILES (legacy_left.csv)
   The released trees learn from legacy cases of January 2023 onward. Between March and December 2026 some cases vanished from those files
   and others appeared. Were they like the rest? Compared by the share closed within 7 days, on the same request types.

3. EMPTY FIELDS (empty_fields.csv)
   A neighborhood is missing for some requests. Is the forecast still honest for them?

Development requests of the eight windows from 3 August to 22 November 2026 for 1 and 3. Descriptive: nothing is fitted.

Run:  python benchmarks/new_modeling/missing_outcomes.py
"""
import sys
import time as clock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from b311.config import DEVELOPMENT_SNAPSHOT, FINAL_HOLDOUT_START
from b311.snapshot import SnapshotStore
from b311.target import CLOSED, COMPETING
from benchmarks.new_modeling.common import (
    REFERENCE, RELEASED, REPORTS, SLOT_CURVE, SmallGroupFound, data_root, load_development, load_new_system, paired, record_run, request_status, say, show, snapshot_of, stored_forecasts, write,
)
from benchmarks.new_modeling.displayed_duration import tenths_said
from benchmarks.new_modeling.page_words import in_ten
from benchmarks.new_modeling.recoverable import Groups, publish, safe_together
from benchmarks.new_modeling.target_dates import EARLIER_IMPORT, boston_from_utc

FOLDER = REPORTS / "missing_outcomes"
MIN_SERVICE, PRIMARY = 300, (1, 3, 7)
TRAINED_ON = ("legacy_2023", "legacy_2024")        # of the files in both imports, those the released trees learn from


def ends(closed: np.ndarray, handed_off: np.ndarray) -> tuple:
    """The two ends for a share: no handed-off request was dealt with in time, and every one of them was."""
    return float(np.mean(closed)), float(np.mean(np.asarray(closed, dtype=bool) | np.asarray(handed_off, dtype=bool)))


def same_types(share: pd.Series, weights: pd.Series) -> float:
    weights = weights.reindex(share.index).fillna(0.0)
    return float((share * weights).sum() / weights.sum())


def main() -> int:
    started = clock.time()
    dev = load_development(log=lambda m: say(m))
    snapshot = snapshot_of(dev)
    prep = load_new_system(dev, log=lambda m: None)
    stored = stored_forecasts("e4_strategies", [REFERENCE, SLOT_CURVE, RELEASED])
    rows = stored[RELEASED].index.to_numpy()
    cases, outcomes = prep.cases.iloc[rows].reset_index(drop=True), prep.outcomes.iloc[rows].reset_index(drop=True)
    assert cases["opened_at"].max() < FINAL_HOLDOUT_START
    service = cases["service_raw"].astype("object").where(cases["service_raw"].notna(), "unknown").to_numpy()
    time_days, state = outcomes["time_days"].to_numpy(), outcomes["state"].to_numpy()
    known = outcomes["follow_up_days"].to_numpy() >= 7.0
    answered = (request_status(prep)[rows] == "supported") & (service != "unknown") & (service != "Illegal Graffiti")
    opened = cases["opened_at"]
    closed = {h: (state == CLOSED) & (time_days <= h) for h in PRIMARY}
    ended = {h: closed[h] | ((state == COMPETING) & (time_days <= h)) for h in PRIMARY}
    chance = {name: stored[name][[f"closed_within_{h}d" for h in PRIMARY]].to_numpy(dtype="float64") for name in stored}
    groups = Groups(len(cases))

    # ================================================================ 1. hand-offs
    table_rows = []
    week = chance[RELEASED][:, PRIMARY.index(7)]
    for name in ["every answered request"] + sorted(pd.Series(service[known & answered]).value_counts().loc[lambda n: n >= MIN_SERVICE].index):
        part = known & answered & ((service == name) if name != "every answered request" else True)
        low, high = ends(closed[7][part], ended[7][part] & ~closed[7][part])
        shares = safe_together({"low": closed[7][part], "high": ended[7][part]})             # the two ends differ by the handed-off requests: where those are few, only the lower end is written
        few = np.isnan(shares["high"])
        table_rows.append({"service": name, "_requests": int(part.sum()), "_closed": int(closed[7][part].sum()), "closed_in_a_week": low, "_ended": np.nan if few else int(ended[7][part].sum()),
                           "closed_or_handed_off_in_a_week": shares["high"], "_handed": np.nan if few else int((ended[7] & ~closed[7])[part].sum()), "handed_off_in_a_week": np.nan if few else high - low,
                           "words_now": in_ten(low), "words_at_the_other_end": np.nan if few else in_ten(high)})
    hand_offs = pd.DataFrame(table_rows).sort_values("handed_off_in_a_week", ascending=False).reset_index(drop=True)
    display = write(hand_offs, FOLDER, "hand_offs")
    show(display, view_of="missing_outcomes/hand_offs.csv", title="1. BETWEEN TWO ENDS: closed within a week if no handed-off request was dealt with, and if every one was")
    table_rows = []
    for label, outcome in (("a hand-off is never closed (the product)", closed), ("a hand-off counts as closed", ended)):
        y = np.column_stack([outcome[h].astype("float64") for h in PRIMARY])
        error = {name: ((p - y) ** 2).mean(axis=1) for name, p in chance.items()}
        for against, what in ((REFERENCE, "service's own curve"), (SLOT_CURVE, "time-slot curve")):
            mask = known & answered
            d, level = paired(error[RELEASED][mask], error[against][mask], opened[mask]), float(error[against][mask].mean())
            table_rows.append({"if": label, "compared_with": what, "_requests": int(mask.sum()), "difference_pct": 100.0 * d["difference"] / level, "low_pct": 100.0 * d["ci_low"] / level, "high_pct": 100.0 * d["ci_high"] / level})
    show(write(pd.DataFrame(table_rows), FOLDER, "hand_offs_ranking"), view_of="missing_outcomes/hand_offs_ranking.csv", title="THE RELEASED MODEL AGAINST THE SIMPLE METHODS AT BOTH ENDS (percent, negative is better)", float_format=lambda v: f"{v:.2f}")

    # ================================================================ 2. cases that left the legacy files, or came
    store = SnapshotStore(data_root() / "snapshots")
    earlier, later = store.load_manifest(EARLIER_IMPORT), store.load_manifest(DEVELOPMENT_SNAPSHOT)
    columns, pieces = ["case_enquiry_id", "open_dt", "closed_dt", "case_status", "type"], []
    for key in TRAINED_ON:
        one, two = (pd.read_csv(store.resource_path(m, key), usecols=columns, dtype="string") for m in (earlier, later))
        for table, is_later in ((one, False), (two, True)):
            clock_of = boston_from_utc if is_later else (lambda text: pd.to_datetime(text.str.slice(0, 19), errors="coerce"))
            opened_at, closed_at = clock_of(table["open_dt"]), clock_of(table["closed_dt"])
            table["in_a_week"] = ((closed_at - opened_at) <= pd.Timedelta(days=7)) & (table["case_status"].str.lower() == "closed").fillna(False)
        both = set(one["case_enquiry_id"]) & set(two["case_enquiry_id"])
        pieces.append(one.assign(where=np.where(one["case_enquiry_id"].isin(both), "in both copies", "gone by December")))
        pieces.append(two[~two["case_enquiry_id"].isin(both)].assign(where="only in the December copy"))
    legacy = pd.concat(pieces, ignore_index=True)
    share = legacy.groupby(["where", "type"], observed=True)["in_a_week"].agg(["size", "mean"])
    stay = share.loc["in both copies"]
    table_rows = []
    for where in ("in both copies", "gone by December", "only in the December copy"):
        part, mix = legacy[legacy["where"] == where], share.loc[where]["size"]
        usual = stay["mean"].reindex(mix.index).dropna()
        table_rows.append({"where": where, "cases": len(part), "_closed": int(part["in_a_week"].sum()), "closed_in_a_week": float(part["in_a_week"].mean()), "cases_of_the_same_types_that_stayed": round(same_types(usual, mix), 3),
                           "_types": int(mix[mix >= 100].size), "most_common_type": mix.idxmax()})
    left = pd.DataFrame(table_rows).drop(columns="_types")
    show(write(left, FOLDER, "legacy_left"), view_of="missing_outcomes/legacy_left.csv", title="2. LEGACY CASES OF 2023 AND 2024: those that vanished and those that appeared between March and December 2026")
    without = legacy[legacy["where"] != "gone by December"]["in_a_week"].mean()
    march = legacy[legacy["where"] != "only in the December copy"]["in_a_week"].mean()
    say(f"closed within a week, all types: {march:.3f} in the March files, {without:.3f} in the December files")

    # ================================================================ 3. empty fields
    empty = cases["neighborhood"].isna().to_numpy()
    y7 = closed[7].astype("float64")
    table_rows = []
    for label, mask in (("neighborhood given", ~empty), ("neighborhood missing", empty)):
        part = known & answered & mask
        table_rows.append({"field": label, "requests": int(part.sum()), "_group": groups.add("empty_fields", label, np.flatnonzero(part), {"closed": closed[7][part]}), "_closed": int(closed[7][part].sum()),
                           "closed_in_a_week": float(y7[part].mean()), "average_forecast": round(float(week[part].mean()), 3), "average_of_the_words": round(float(tenths_said(week[part]).mean()), 3),
                           "squared_error": round(float(((week[part] - y7[part]) ** 2).mean()), 4)})
    show(publish(pd.DataFrame(table_rows), FOLDER, "empty_fields", groups, "requests", {"closed": "closed_in_a_week"}, within=[]), view_of="missing_outcomes/empty_fields.csv", title="3. IS THE FORECAST STILL HONEST WHERE A FIELD IS EMPTY? (closed within a week)")
    left_over = groups.problems()
    if left_over:
        raise SmallGroupFound(f"{len(left_over)} small group(s) can be worked out by combining tables, the first: {left_over[0]}")

    moved = hand_offs[(hand_offs["service"] != "every answered request") & hand_offs["words_at_the_other_end"].notna() & (hand_offs["words_now"] != hand_offs["words_at_the_other_end"])]
    record_run("missing_outcomes", snapshot, {"min_service": MIN_SERVICE, "earlier_legacy_import": EARLIER_IMPORT}, {"services": int(len(hand_offs) - 1), "words_would_change_for": sorted(moved["service"])}, clock.time() - started)
    say(f"\nthe words would change for {len(moved)} of {len(hand_offs) - 1} services; tables in {FOLDER.relative_to(ROOT).as_posix()}; {clock.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
