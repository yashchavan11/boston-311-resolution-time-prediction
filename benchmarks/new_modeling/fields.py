"""Every field of every table of the new modeling research, classified.

The rule is stated and applied by ``benchmarks/request_signals/report_fields.py``: no count of requests from 1 to 10,
no value computed from fewer than 11 requests, no share whose numerator or complement is from 1 to 10, no percentile
without 11 requests on each side and never a largest or smallest value, and nothing that gives a held-back value away.

A table without an entry here, or a column without one, cannot be written or printed by ``common``. So a new column
has to be declared before it can exist, and declaring it is what puts it under the rule. Columns whose names start
with an underscore are checked against and never published: they hold the numerator or the denominator of a share.

Two habits of this file
-----------------------
A denominator that is not published is a plain count. Declaring it part of a published count would make the rule hold
it back whenever the two differ by a few requests, and every share computed from it with it. The few requests are
protected by not writing the denominator at all.

A numerator is declared part of its denominator. That is what makes the rule look at the complement.
"""
from __future__ import annotations

from typing import Dict

from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, SETTING, Field, Table, count, follows, quantile, share, stat  # noqa: F401

MANY = "every row is computed on a study population of thousands of requests"

# Columns that mean the same thing wherever they appear in this research. A table's own entries come after these and win.
NAMES: Dict[str, Field] = {
    "system": KEY, "service": KEY, "department": KEY, "team": KEY, "population": KEY, "model": KEY, "fold": KEY, "compared_with": KEY, "group": KEY, "what": KEY,
    "horizon_days": SETTING, "month": KEY, "week": KEY, "weekday": KEY, "year": KEY, "stretch": KEY,
}


def _table(fields: Dict[str, Field], **more) -> Table:
    return Table({**NAMES, **fields}, **more)


# How often a group of requests met its target: a share of the requests whose target moment lies inside development.
_MET = {"_due": COUNT, "_met": count(part_of="_due"), "met": share("_due", k="_met")}
# The same, with the share of the group's requests whose target moment lies inside development.
_DUE = {"_due_k": count(part_of="requests"), "share_due": share("requests", k="_due_k"), **_MET}


def _later(more: int) -> Dict[str, Field]:
    """Of the requests still open at their target and old enough to say: the share closed within ``more`` more days."""
    return {f"_n_{more}_more": COUNT, f"_k_{more}_more": count(part_of=f"_n_{more}_more"), f"of_those_closed_within_{more}_more_days": share(f"_n_{more}_more", k=f"_k_{more}_more")}


REGISTRY: Dict[str, Table] = {
    # ---- the City's target closure date: what it is (target_dates.py) ------------------------------------------------------------------
    "target_dates/coverage.csv": _table({"requests": COUNT, "_with": count(part_of="requests"), "with_a_target": share("requests", k="_with")}),
    # In each population the three rows split its requests, so where one row is held back a second one is too.
    "target_dates/offsets.csv": _table({"requests": COUNT, "_all": COUNT, "share": share("_all", k="requests")}, rows_split=(("requests", ("population",)),)),
    "target_dates/durations.csv": _table({"target_days": KEY, "requests": COUNT, "_all": COUNT, "share_of_requests": share("_all", k="requests")}, rows_split=(("requests", ()),)),
    "target_dates/working_day_rules.csv": _table({
        "requests": COUNT, "_with": COUNT, "_whole": count(part_of="_with"), "a_whole_number_of_days": share("_with", k="_whole"),
        "_working": count(part_of="_with"), "target_on_a_working_day": share("_with", k="_working"), "usual_working_days": stat("_with"),
        "_at_usual": count(part_of="_with"), "at_the_usual_working_days": share("_with", k="_at_usual"),
        "_at_hour": count(part_of="_with"), "at_the_usual_time_of_day": share("_with", k="_at_hour")}),
    "target_dates/by_service.csv": _table({
        "requests": COUNT, "_with": COUNT, "usual_target_days": stat("_with"), "_at_usual": count(part_of="_with"), "share_at_the_usual_target": share("_with", k="_at_usual"),
        "targets_with_11_or_more_requests": OTHER, "_recent": COUNT, "current_target_days": stat("_recent"), **_DUE,
        "_n_twice": COUNT, "_k_twice": count(part_of="_n_twice"), "closed_within_twice_the_target": share("_n_twice", k="_k_twice"),
        "_open": count(part_of="_due"), "still_open_at_the_target": share("_due", k="_open"), **_later(7), **_later(30), **_later(90)}),
    # The departments split all requests, and the last row is the rest. In each row the three kinds of target split the requests with a target:
    # the script holds back a second share where one is too small to write (target_dates.protect_a_split), because the split is of a count
    # that is not published and the rule's own check of a split needs its columns in the file.
    "target_dates/by_department.csv": _table({
        "requests": COUNT, "services": OTHER, "_with": COUNT, "_k1": count(part_of="_with"), "_k23": count(part_of="_with"), "_klong": count(part_of="_with"),
        "target_1_day": share("_with", k="_k1"), "target_2_or_3_days": share("_with", k="_k23"), "target_longer": share("_with", k="_klong"), **_DUE},
        rows_split=(("requests", ()),)),
    "target_dates/by_month.csv": _table({"requests": COUNT, **_MET}, rows_split=(("requests", ()),)),
    # A service's months split its requests, which by_service.csv gives.
    "target_dates/by_service_month.csv": _table({"requests": COUNT, **_MET}, rows_split=(("requests", ("service",)),)),
    # A service's targets split its requests, which by_service.csv gives. The last row of each service is the rest.
    "target_dates/target_changes.csv": _table({
        "target": KEY, "first_month": KEY, "last_month": KEY, "requests": COUNT, **_DUE, "_n7": COUNT, "_k7": count(part_of="_n7"), "closed_7d": share("_n7", k="_k7"),
        "_n30": COUNT, "_k30": count(part_of="_n30"), "closed_30d": share("_n30", k="_k30")}, rows_split=(("requests", ("service",)),)),
    # The number still open at the start of each stretch is not published: two of them in a row would give the closures and hand-offs between them.
    "target_dates/closing_by_stretch.csv": _table({
        "target_days": SETTING, "from_days": SETTING, "to_days": SETTING, "_open": COUNT, "_closed": count(part_of="_open"), "closed_in_it": share("_open", k="_closed"),
        "closed_per_day": follows("closed_in_it")}),
    "target_dates/around_the_deadline.csv": _table({
        "mark_hours": SETTING, "requests_with_a_target_of_days": SETTING, "open_before": COUNT, "_closed_before": count(part_of="open_before"),
        "closed_in_the_tenth_before": share("open_before", k="_closed_before"), "_open_at_the_mark": COUNT, "_closed_after": count(part_of="_open_at_the_mark"),
        "closed_in_the_tenth_after": share("_open_at_the_mark", k="_closed_after"), "before_over_after": follows("closed_in_the_tenth_before", "closed_in_the_tenth_after")}),
    "target_dates/first_seen.csv": _table({
        "requests": COUNT, "_with": count(part_of="requests"), "with_a_target": share("requests", k="_with"),
        "_whole": count(part_of="requests"), "target_a_whole_number_of_days_after_the_opening": share("requests", k="_whole"),
        "_comparable": COUNT, "_as_expected": count(part_of="_comparable"), "target_is_the_current_one_of_its_service": share("_comparable", k="_as_expected")}),
    "target_dates/changed_between_copies.csv": _table({
        "requests_in_both_copies": COUNT, "target_differs": count(part_of="requests_in_both_copies"), "target_and_service_name_both_differ": count(part_of="target_differs"),
        "service_name_differs": count(part_of="requests_in_both_copies"), "target_empty_in_the_earlier_copy_and_filled_in_the_later": count(part_of="requests_in_both_copies")}),
    "target_dates/legacy_by_year.csv": _table({
        "requests": COUNT, "_with": count(part_of="requests"), "with_a_target": share("requests", k="_with"), "_working": count(part_of="_with"),
        "target_on_a_working_day": share("_with", k="_working"), **_MET}, rows_split=(("requests", ()),)),
    "target_dates/legacy_versions.csv": _table({
        "legacy_file": KEY, "cases_in_both_versions": COUNT, "_have_k": count(part_of="cases_in_both_versions"), "with_a_target_in_both": share("cases_in_both_versions", k="_have_k"),
        "_have": COUNT, "_same": count(part_of="_have"), "target_is_the_same_moment": share("_have", k="_same"), "target_differs": COUNT, "target_in_one_version_only": COUNT}),
}

RUN = {"experiment": KEY, "recorded_at_utc": KEY, "code": KEY, "code.*": KEY, "code_files_not_in_the_commit.*": KEY, "data.*": KEY, "features_hash": KEY, "seconds": OTHER,
       "settings.*": SETTING}
LEDGER: Dict[str, Table] = {
    "target_dates": Table({**RUN, "results.requests": COUNT, "results.with_a_target": share("results.requests"), "results.requests_due": COUNT,
                           "results.met": share("results.requests_due"), "results.services_listed": OTHER, "results.services_on_a_working_day_rule.*": KEY,
                           "results.services_whose_target_changed.*": KEY,
                           "results.share_of_requests_at_their_service_usual_target": stat(certified="a share of the 95,913 development requests that carry a target, with "
                                                                                                    "hundreds of requests on each side of it")}),
}
