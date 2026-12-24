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

from benchmarks.new_modeling.clock_blend_fields import TABLES as CLOCK_BLEND_TABLES
from benchmarks.new_modeling.maturity_fields import TABLES as MATURITY_TABLES
from benchmarks.new_modeling.publication_fields import TABLES as PUBLICATION_TABLES

from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, SETTING, Field, Table, count, follows, quantile, share, stat  # noqa: F401

MANY = "every row is computed on a study population of thousands of requests"

# Columns that mean the same thing wherever they appear in this research. A table's own entries come after these and win.
NAMES: Dict[str, Field] = {
    "system": KEY, "service": KEY, "department": KEY, "team": KEY, "population": KEY, "model": KEY, "fold": KEY, "compared_with": KEY, "group": KEY, "what": KEY,
    "horizon_days": SETTING, "month": KEY, "week": KEY, "weekday": KEY, "year": KEY, "stretch": KEY,
    "_group": OTHER,                                      # the number of the row's group in recoverable.Groups, never published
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


def _shares_of(group: str, *names: str) -> Dict[str, Field]:
    """Shares of one group, each with its numerator in a helper column. Which of them may stand side by side is decided in the script (displayed_duration.safe_together)."""
    return {column: field for name in names for column, field in ((f"_{name}", count(part_of=group)), (name, share(group, k=f"_{name}")))}


_JUDGED = ("closed_by_the_stated_time", "closed_about_then", "badly_late")
_STRICT = ("closed_by_the_stated_time", "closed_between_half_and_twice", "not_closed_after_three_times")
_DECIDED = "a word for whether shares of at least 200 requests lie inside the declared limits, or that there are fewer than 200"

REGISTRY: Dict[str, Table] = {
    **MATURITY_TABLES,
    **CLOCK_BLEND_TABLES,
    **PUBLICATION_TABLES,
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

    # ---- the displayed duration of a new request (displayed_duration.py) ---------------------------------------------------------------
    # The bands split the checked requests of a model, and the parts of the day split those of the released model again.
    "displayed_duration/by_statement.csv": _table({
        "stated": KEY, "checked": COUNT, **_shares_of("checked", "closed_by_half_the_time", "closed_by_the_stated_time", "closed_by_twice_the_time", "closed_by_three_times",
                                                     "closed_about_then", "badly_late")}, rows_split=(("checked", ("model",)),)),
    "displayed_duration/by_part_of_day.csv": _table({"filed": KEY, "checked": COUNT, **_shares_of("checked", *_JUDGED)}, rows_split=(("checked", ()),)),
    "displayed_duration/by_service.csv": _table({
        "show": stat(certified=_DECIDED), "checked": COUNT, "usual_wording": stat("checked"), **_shares_of("checked", *_JUDGED), "verdict": stat(certified=_DECIDED),
        "_lately": COUNT, "_given": count(part_of="_lately"), "given_a_duration": share("_lately", k="_given"),
        "_week": COUNT, "said_closed_in_a_week": stat("_week"), "_in_a_week": count(part_of="_week"), "closed_in_a_week": share("_week", k="_in_a_week"),
        "weekly_sentence": stat(certified=_DECIDED), "_closures": COUNT, "_resolved": count(part_of="_closures"), "closures_marked_resolved": share("_closures", k="_resolved"),
        "_noted": count(part_of="_closures"), "closures_marked_noted": share("_closures", k="_noted")}),
    "displayed_duration/verdict_over_time.csv": _table({"chosen_on": KEY, "verdict": stat(certified=_DECIDED)}),
    # The last row of each group is the sum of the six above it.
    "displayed_duration/later_requests.csv": _table({
        "chosen_on": KEY, "services": OTHER, "checked": COUNT, **_shares_of("checked", *_JUDGED), **{f"{name}_{end}": stat("checked") for name in _JUDGED for end in ("low", "high")}},
        rows_split=(("checked", ("group",)),)),
    "displayed_duration/coverage.csv": _table({"chosen_on": KEY, "shown": KEY, "requests": COUNT, "_all": COUNT, "share_of_answered_requests": share("_all", k="requests")},
                                              rows_split=(("requests", ("chosen_on",)), ("requests", ("shown",)))),
    # The variants choose overlapping sets of services. No count is given, and shares have two decimal places, so that two rows cannot be subtracted.
    "displayed_duration/variants.csv": _table({
        "variant": KEY, "_checked": COUNT, "services_on_23_november": OTHER, "share_of_answered_requests": stat("_checked"), **{name: stat("_checked") for name in _JUDGED}}),
    "displayed_duration/comparators.csv": _table({
        "measure": KEY, "requests": COUNT, "released": stat("requests"), "other": stat("requests"), "difference": stat("requests"), "ci_low": stat("requests"), "ci_high": stat("requests")}),
    "displayed_duration/weekly_words.csv": _table({"shown": KEY, "worded": KEY, "requests": COUNT, **_shares_of("requests", "closed_in_a_week")}, rows_split=(("requests", ("shown",)),)),
    "displayed_duration/coverage_now.csv": _table({"shown": KEY, "requests": COUNT, "_all": COUNT, "share_of_answered_requests": share("_all", k="requests")}, rows_split=(("requests", ()),)),
    # After the independent review: the strict rule and the sentence. No count per service, because by_service.csv gives one of nearly the same requests.
    "displayed_duration/strict_by_service.csv": _table({
        "show": stat(certified=_DECIDED), "_checked": COUNT, "usual_duration": stat("_checked"), **_shares_of("_checked", *_STRICT), "strict_verdict": stat(certified=_DECIDED),
        "_asked": COUNT, "usual_sentence": stat("_asked"), "said": stat("_asked"), "_closed": count(part_of="_asked"), "closed_in_that_time": share("_asked", k="_closed"), "sentence": stat(certified=_DECIDED)}),
    "displayed_duration/strict_later.csv": _table({"checked": COUNT, "services": OTHER, **_shares_of("checked", *_STRICT)}),
    "displayed_duration/strict_broke.csv": _table({"in_the_two_weeks_after": KEY, "times": OTHER}),
    "displayed_duration/strict_over_time.csv": _table({"checks_with_enough_requests": OTHER, "passed": OTHER, "passes_on_23_november": stat(certified=_DECIDED)}),
    "displayed_duration/day_words.csv": _table({"within": KEY, "worded": KEY, "requests": COUNT, **_shares_of("requests", "closed_in_that_time")}, rows_split=(("requests", ()),)),
    "displayed_duration/day_words_later.csv": _table({"in_the_two_weeks_after": KEY, "times": OTHER}),
    "displayed_duration/coverage_strict.csv": _table({"shown": KEY, "requests": COUNT, "_all": COUNT, "share_of_answered_requests": share("_all", k="requests")}, rows_split=(("requests", ()),)),
    # Counts of services in two-week windows, not of requests.
    "displayed_duration/what_broke.csv": _table({"in_the_two_weeks_after": KEY, "times": OTHER}),
    "displayed_duration/share_sentence.csv": _table({"at_the_last_check": KEY, "within": KEY, "worded": KEY, "requests": COUNT, **_shares_of("requests", "closed_in_that_time")},
                                                    rows_split=(("requests", ("at_the_last_check",)),)),
    "displayed_duration/sentence_by_service.csv": _table({
        "_requests": COUNT, "usual_sentence": stat("_requests"), "said": stat("_requests"), "_closed": count(part_of="_requests"),
        "closed_in_that_time": share("_requests", k="_closed"), "sentence": stat(certified=_DECIDED)}),
    "displayed_duration/more_than.csv": _table({"worded": KEY, "requests": COUNT, **_shares_of("requests", "closed_before_that", "closed_in_a_week")}),
    "displayed_duration/range_words.csv": _table({"sentence": KEY, "stands_for": SETTING, "requests": COUNT, **_shares_of("requests", "inside_the_range", "after_the_range")}),
}

_CHANGE = lambda of, *names: {f"{name}{end}": stat(of) for name in names for end in ("_pct", "_low", "_high", "")}

REGISTRY.update({
    # ---- the City's target as part of a forecast (target_forecasts.py) -----------------------------------------------------------------
    # The rows of one target share their requests, and the row "any" is all of them.
    "target_forecasts/target_met.csv": _table({
        "target_days": KEY, "requests": COUNT, **_shares_of("requests", "closed_by_the_target"), "average_forecast": stat("requests"), "squared_error": stat("requests"),
        "against_the_record_pct": stat("requests"), "low_pct": stat("requests"), "high_pct": stat("requests")}),
    "target_forecasts/target_met_words.csv": _table({"worded": KEY, "requests": COUNT, **_shares_of("requests", "closed_by_the_target")}, rows_split=(("requests", ()),)),
    "target_forecasts/target_met_by_service.csv": _table({
        "target_days": stat("_requests"), "_requests": COUNT, "said": stat("_requests"), "_met": count(part_of="_requests"), "closed_by_the_target": share("_requests", k="_met"),
        "sentence": stat(certified=_DECIDED)}),
    "target_forecasts/target_met_later.csv": _table({"in_the_two_weeks_after": KEY, "times": OTHER}),
    "target_forecasts/primary.csv": _table({
        "requests": COUNT, "primary_brier": stat("requests"), "difference_pct": stat("requests"), "low_pct": stat("requests"), "high_pct": stat("requests")}),
    "target_forecasts/target_itself.csv": _table({"_requests": COUNT, "difference_pct": stat("_requests"), "low_pct": stat("_requests"), "high_pct": stat("_requests")}),
    "target_forecasts/by_horizon.csv": _table({"_requests": COUNT, "difference_pct": stat("_requests"), "low_pct": stat("_requests"), "high_pct": stat("_requests")}),
    "target_forecasts/policy_change.csv": _table({
        "_requests": COUNT, "squared_error_of_the_service_curve": stat("_requests"), "difference_pct": stat("_requests"), "low_pct": stat("_requests"), "high_pct": stat("_requests")}),
    "target_forecasts/made_young.csv": _table({
        "days_of_history": SETTING, "start": KEY, "_requests": COUNT, "services": OTHER, "primary_brier": stat("_requests"), "gain_of_full_history_recovered_pct": stat("_requests"),
        **_CHANGE("_requests", "against_the_released_start", "against_the_scaled_start")}),
})

_WAYS = ("closed within an hour", "closed in an hour to a day", "closed in 1 to 7 days", "closed in 7 to 30 days", "closed after more than 30 days", "handed to another queue", "still open")
_KINDS = ("resolved", "noted", "not_stated")
_LIMIT = {"_requests": COUNT, "squared_error": stat("_requests"), "explained_pct": stat("_requests"), "against_the_released_model_pct": stat("_requests"), "low_pct": stat("_requests"), "high_pct": stat("_requests")}
_CONTEST = {"question": KEY, "_requests": COUNT, "squared_error": stat("_requests"), "difference_pct": stat("_requests"), "low_pct": stat("_requests"), "high_pct": stat("_requests")}

REGISTRY.update({
    # ---- quick and long requests (fast_and_slow.py). The parts of a split are settled in the script (recoverable.safe_split) ------------
    "fast_and_slow/what_becomes.csv": _table({"_requests": COUNT, **_shares_of("_requests", *_WAYS)}),
    "fast_and_slow/how_closed.csv": _table({"closed": KEY, "requests": COUNT, **_shares_of("requests", *_KINDS)}),
    "fast_and_slow/what_explains.csv": _table({"question": KEY, "when": KEY, "_requests": COUNT, "explained_pct": stat("_requests")}),
    "fast_and_slow/predictable.csv": _table({"question": KEY, "_requests": COUNT, "explained_pct": stat("_requests"), "explained_inside_a_service_pct": stat("_requests")}),
    "fast_and_slow/clean_up_days.csv": _table({
        "closed": KEY, "requests": COUNT, "_all": COUNT, "share_of_old_closings": share("_all", k="requests"), "service_days": OTHER, **_shares_of("requests", *_KINDS)},
        rows_split=(("requests", ()),)),
    "fast_and_slow/apart.csv": _table(_CONTEST),
    "fast_and_slow/split_or_not.csv": _table(_CONTEST),
})

_spot = lambda group: {"_before": count(part_of=group), "reported_in_the_14_days_before": share(group, k="_before"), "_after": count(part_of=group),
                       "reported_in_the_14_days_after": share(group, k="_after")}

REGISTRY.update({
    # ---- what a closure means, and whether the record stays (closure_meaning.py) --------------------------------------------------------
    "closure_meaning/again_at_the_spot.csv": _table({
        "marked": KEY, "requests": COUNT, **_spot("requests"), "before_on_the_same_services": stat("requests"), "after_on_the_same_services": stat("requests"), "after_over_before": stat("requests")}),
    "closure_meaning/again_by_service.csv": _table({
        "marked": KEY, "_requests": COUNT, **_spot("_requests"), "after_over_before": follows("reported_in_the_14_days_before", "reported_in_the_14_days_after")}),
    # ---- a method for each service (service_policy.py) ----------------------------------------------------------------------------------
    "service_policy/policies.csv": _table({"procedure": KEY, "_requests": COUNT, "squared_error": stat("_requests"), "difference_pct": stat("_requests"), "low_pct": stat("_requests"), "high_pct": stat("_requests")}),
    "service_policy/methods.csv": _table({"method": KEY, "_requests": COUNT, "squared_error": stat("_requests"), "difference_pct": stat("_requests"), "low_pct": stat("_requests"), "high_pct": stat("_requests")}),
    "service_policy/by_kind.csv": _table({
        "kind": KEY, "_requests": COUNT, "squared_error_of_the_released_model": stat("_requests"), **_CHANGE("_requests", "each_service", "each_kind", "weighted_mix", "hindsight")}),
    "service_policy/choices.csv": _table({"chosen_on": KEY, "method": stat(certified="a choice made on at least 300 past requests of the service: services with fewer are not listed")}),
    # ---- days on which the City works at holiday pace (days_off.py) ---------------------------------------------------------------------
    "days_off/days.csv": _table({"day": KEY, "requests": COUNT, "years": OTHER, "belongs_in_the_calendar": stat("requests"),
                                 **{name.format(h): stat("requests") for h in (8, 24) for name in ("usually_closed_in_{}h_pct", "difference_in_{}h_points", "low_{}h", "high_{}h")}}),
    "days_off/holiday_weeks.csv": _table({"requests_for": KEY, "requests": COUNT, "usually_closed_in_24h_pct": stat("requests"), "difference_points": stat("requests"), "low": stat("requests"), "high": stat("requests")}),
    # ---- what the file does not say (missing_outcomes.py) ------------------------------------------------------------------------------
    "missing_outcomes/hand_offs.csv": _table({
        "_requests": COUNT, "_closed": count(part_of="_requests"), "closed_in_a_week": share("_requests", k="_closed"), "_ended": count(part_of="_requests"),
        "closed_or_handed_off_in_a_week": share("_requests", k="_ended"), "_handed": count(part_of="_requests"), "handed_off_in_a_week": share("_requests", k="_handed"),
        "words_now": follows("closed_in_a_week"), "words_at_the_other_end": follows("closed_or_handed_off_in_a_week")}),
    "missing_outcomes/hand_offs_ranking.csv": _table({"if": KEY, "_requests": COUNT, "difference_pct": stat("_requests"), "low_pct": stat("_requests"), "high_pct": stat("_requests")}),
    "missing_outcomes/legacy_left.csv": _table({
        "where": KEY, "cases": COUNT, "_closed": count(part_of="cases"), "closed_in_a_week": share("cases", k="_closed"), "cases_of_the_same_types_that_stayed": stat("cases"), "most_common_type": stat("cases")}),
    "missing_outcomes/empty_fields.csv": _table({
        "field": KEY, "requests": COUNT, "_closed": count(part_of="requests"), "closed_in_a_week": share("requests", k="_closed"), "average_forecast": stat("requests"),
        "average_of_the_words": stat("requests"), "squared_error": stat("requests")}),
    # ---- how much there is to gain (headroom.py) ---------------------------------------------------------------------------------------
    "headroom/limit.csv": _table(_LIMIT),
    "headroom/candidate.csv": _table(_LIMIT),
    # ---- the life of a request across daily copies (lifecycle.py): one day's counts, already published by the request-signals research ----
    "lifecycle/when_testable.csv": _table({
        "what_happens_to_a_request": KEY, "idea": KEY, "seen_in_one_day": COUNT, "per_day_from": SETTING, "per_day_to": SETTING, "needed": SETTING,
        "enough_by_at_the_earliest": SETTING, "enough_by_at_the_latest": SETTING, "outcomes_may_be_read_from": SETTING}),
    "closure_meaning/resolved_share.csv": _table({"in_the_two_weeks_after": KEY, "times": OTHER}),
    "closure_meaning/records_later.csv": _table({"cases": count(part_of="_of"), "of": KEY, "_of": COUNT, "share": share("_of", k="cases")}),
    "closure_meaning/still_open_in_march.csv": _table({
        "still_open_in_march": KEY, "cases": COUNT, "_closed": count(part_of="cases"), "closed_by_22_november": share("cases", k="_closed"), "_type": count(part_of="cases"),
        "type_changed": share("cases", k="_type")}),
})

RUN = {"experiment": KEY, "recorded_at_utc": KEY, "code": KEY, "code.*": KEY, "code_files_not_in_the_commit.*": KEY, "data.*": KEY, "features_hash": KEY, "seconds": OTHER,
       "settings.*": SETTING}
LEDGER: Dict[str, Table] = {
    "days_off": Table({**RUN, "results.belongs_in_the_calendar.*": KEY, "results.difference_in_24h_points.*": stat(certified="a difference of shares over thousands of legacy requests, from the table days.csv")}),
    "missing_outcomes": Table({**RUN, "results.services": OTHER, "results.words_would_change_for.*": KEY}),
    "headroom": Table({**RUN, "results.*": stat(certified="a difference of average scores over tens of thousands of requests")}),
    "service_policy": Table({**RUN, "results.procedures_over_the_bar.*": KEY, "results.difference_pct.*": stat(certified="a difference of average scores over tens of thousands of requests")}),
    "closure_meaning": Table({**RUN, "results.services_compared": OTHER, "results.after_over_before.*": stat(certified="a ratio of two shares of thousands of requests"),
                              "results.noted_minus_resolved_low": stat(certified="the end of an interval over thousands of requests"),
                              "results.noted_minus_resolved_high": stat(certified="the end of an interval over thousands of requests"),
                              "results.resolved_share_held": OTHER, "results.resolved_share_checks": OTHER, "results.legacy_cases_in_both_copies": COUNT}),
    "fast_and_slow": Table({**RUN, "results.services": OTHER, "results.candidates_over_the_bar.*": KEY,
                            "results.all_requests_pct.*": stat(certified="a difference of average scores over tens of thousands of requests")}),
    "target_forecasts": Table({**RUN, "results.target_met_requests": COUNT, "results.released_against_the_record_pct": stat("results.target_met_requests"),
                               "results.sentence_still_held": OTHER, "results.sentence_later_checks": OTHER,
                               "results.all_requests_pct.*": stat(certified="a difference of average scores over tens of thousands of requests"),
                               "results.made_young_recovered_pct.*": stat(certified="a ratio of average scores over tens of thousands of requests")}),
    "displayed_duration": Table({**RUN, "results.answered": COUNT, "results.with_a_duration": share("results.answered"), "results.typical_duration.*": KEY,
                                 "results.weekly_sentence.*": KEY, "results.no_number.*": KEY, "results.later_requests.*.checked": COUNT,
                                 "results.later_requests.*": stat(certified="taken from the table later_requests.csv, where it was held to the rule beside its count"),
                                 "results.qualified_service_windows_with_100_requests": OTHER, "results.of_which_still_met_the_rule": OTHER,
                                 "results.weekly_service_windows_with_100_requests": OTHER, "results.of_which_the_sentence_still_held": OTHER}),
    "target_dates": Table({**RUN, "results.requests": COUNT, "results.with_a_target": share("results.requests"), "results.requests_due": COUNT,
                           "results.met": share("results.requests_due"), "results.services_listed": OTHER, "results.services_on_a_working_day_rule.*": KEY,
                           "results.services_whose_target_changed.*": KEY,
                           "results.share_of_requests_at_their_service_usual_target": stat(certified="a share of the 95,913 development requests that carry a target, with "
                                                                                                    "hundreds of requests on each side of it")}),
}
