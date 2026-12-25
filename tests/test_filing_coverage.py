"""Does changing the filing curve change whether a fresh answer contains a number?"""
from __future__ import annotations

import asyncio
from itertools import combinations_with_replacement
import math

import numpy as np
import pandas as pd
import pytest

from b311 import config, features
from b311.clock import local_to_utc
from b311.closure import NOT_CLOSED
from b311.release import service_options
from b311.serving import display, filing, predictor
from b311.target import median_days
from benchmarks.service import check_filing_measurement as exercise


def test_policy_and_wording_abstentions_both_stay_in_the_initial_denominator(tmp_path, monkeypatch):
    monkeypatch.setattr(predictor, "FLOOR_FILE", exercise.ROOT / "b311/release_floor.json")
    app = exercise.build_example(tmp_path)
    p = app.state.service.predictor
    expected = exercise.coverage_expectations(p, filing.load_display_checks())
    held, unlisted = "Illegal Graffiti", "Example with no display evidence"
    assert expected[held] == expected[unlisted] == (True, False)
    assert p.services[held]["held_back_by_policy"] is True
    assert p.services[held]["status"] == "limited"
    assert p.services[unlisted]["status"] == "supported"

    frame, _ = exercise.cohort(app)
    observed = frame[frame["mode"] != "unknown"]
    assert observed.initially_supported.all()
    assert (observed["mode"] == "no_number").any()
    assert set(frame.loc[frame["mode"] == "unknown", "initially_supported"]) == {True, False}

    # Cross a cache boundary with the same verified release. The type or
    # headline can change, but the presence of a number must agree with the
    # service-only expectation in every default and selectable location.
    async def compare_steps():
        checks = filing.load_display_checks()
        templates = filing.FilingTemplates(checks)
        for seconds in (1, 299, 300):
            when = exercise.OBSERVED + pd.Timedelta(seconds=seconds)
            for name, (_, eligible) in expected.items():
                for area in (None, *p.neighborhoods):
                    body = await templates.answer(p, name, area, when)
                    raw = p.predict(name, area, when, for_display=True)
                    direct = filing.resident_projection(p, raw, when, checks)
                    assert body["answer"] == direct["answer"]
                    assert (body["estimate"] is not None) == eligible
                    assert (body["answer"]["kind"] == "new_request") == eligible

    asyncio.run(compare_steps())

    # Do not extrapolate the coverage rule to a policy that hides the weekly fallback.
    monkeypatch.setitem(p.bundle.options["release_policy"]["horizon_notes"], "7", "Pending")
    with pytest.raises(ValueError, match="invented filing"):
        exercise.coverage_expectations(p, filing.load_display_checks())


@pytest.mark.parametrize("day", ["2026-03-09", "2026-11-02"])
def test_initial_support_from_the_bundle_equals_the_replay_opening_rule(day):
    """Exercise the 56-day wall-clock windows at both edges, including DST."""
    cutoff = pd.Timestamp(day) + pd.Timedelta(hours=8, minutes=30)
    # Age 63 days is exactly the lower edge of the week-old 56-day window.
    # Age 7 days lies on the excluded right edge.
    ages = {
        "exact minimum": [35] * 30 + [8] * 70,
        "too new": [35] * 29 + [8] * 71,
        "week not yet mature": [35] * 30 + [8] * 69 + [7],
        "left edge": [35] * 30 + [8] * 69 + [63, 4],
        "before left edge": [35] * 30 + [8] * 69 + [64, 4],
        "sparse": [2] * 29,
    }
    records = [(name, cutoff - pd.Timedelta(days=age)) for name, days in ages.items() for age in days]
    frame = pd.DataFrame(records, columns=["service_raw", "opened_at"])
    frame["opened_at_utc"] = local_to_utc(frame.opened_at)
    frame["neighborhood"] = None
    frame["is_closed"] = False
    frame["closed_at"] = pd.NaT
    frame["closed_at_utc"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    frame["closure_class"] = NOT_CLOSED
    support = features.support_table(frame, [cutoff])
    replay = features.support_status(support, config.SUPPORT_FULL_CASES, config.SUPPORT_MIN_CASES,
                                     month_old_cases=config.SUPPORT_MONTH_OLD_CASES)
    state = features.build_state(frame, [cutoff], valid_until=cutoff)
    actual = {x["name"]: x["status"] for x in service_options(state, cutoff)}
    assert actual == replay.xs(cutoff, level="cutoff").to_dict()
    assert actual == {"exact minimum": "supported", "too new": "limited", "week not yet mature": "limited",
                      "left edge": "supported", "before left edge": "limited", "sparse": "unsupported"}


@pytest.mark.parametrize("day", ["2026-03-08", "2026-11-01", "2026-11-03"])
def test_five_minute_floor_cannot_move_an_opening_to_another_publication(day):
    assert predictor.TIME_STEP_MINUTES == 5
    times = pd.Series(pd.date_range(day, periods=24 * 60, freq="min")) + pd.Timedelta(seconds=59)
    actual = features.information_cutoff(times)
    pd.testing.assert_series_equal(actual, features.information_cutoff(times.dt.floor("5min")))
    today = pd.Timestamp(day) + pd.Timedelta(hours=8, minutes=30)
    assert actual.iloc[12 * 60 - 1] == today - pd.Timedelta(days=1)
    assert actual.iloc[12 * 60] == today


def estimate(days, probabilities, pending=(30,)):
    """The same median interpolation and pending-horizon convention as the filing path."""
    p = np.asarray(probabilities, dtype=float)
    median = median_days(p[None, :], list(days))[0]
    return {"typical_days": None if np.isnan(median) else float(median),
            "closed_within": [{"days": h, "probability": float(v),
                               **({"validation": "Pending"} if h in pending else {})}
                              for h, v in zip(days, p)]}


def test_all_filing_lists_keep_a_number_even_when_the_duration_falls_back():
    checks = filing.load_display_checks()
    listings = {**dict.fromkeys(checks["typical_duration"], display.DURATION),
                **dict.fromkeys(checks["share_sentence"], display.SHARE)}
    assert len(listings) == 22
    for name, form in listings.items():
        assert filing.new_request_form(checks, name) == form
    assert filing.new_request_form(checks, "Illegal Graffiti") == display.NO_NUMBER
    assert filing.new_request_form(checks, "Invented unlisted") == display.NO_NUMBER

    # Monotone curves spanning the median and 65% cutoffs, including adjacent
    # floats and the two extreme shares. The inputs may change with area or step.
    grid = (0., math.nextafter(.5, 0), .5, math.nextafter(.65, 0), .65, 1.)
    for suffix in ((), (14,), (30,), (14, 30)):
        days = (1, 3, 7, *suffix)
        for probabilities in combinations_with_replacement(grid, len(days)):
            raw = estimate(days, probabilities)
            for form in (display.DURATION, display.SHARE, display.NO_NUMBER):
                answer = display.new_request_answer(raw, "supported", show=form)
                shown = answer["shown"] is not None
                stated = answer["stated"] is not None
                assert not (shown and stated)
                assert (shown or stated) == (form != display.NO_NUMBER)
                checked_median = any(p >= .5 and h != 30 for h, p in zip(days, probabilities))
                assert shown == (form == display.DURATION and checked_median)
                if stated:
                    deadline = next((h for h, p in zip(days[:3], probabilities) if p >= .65), 7)
                    assert answer["stated"]["within_days"] == deadline


def test_a_number_can_change_kind_and_deadline_and_the_checked_week_is_essential():
    def answer(probs, pending=(30,)):
        curve = estimate((1, 3, 7, 14, 30), probs, pending)
        return display.new_request_answer(curve, "supported", show=display.DURATION)

    assert answer((.5, .6, .7, .8, .9))["shown"] is not None
    late = answer((.1, .2, .3, .4, .5))
    assert late["shown"] is None and late["stated"]["within_days"] == 7
    for p, deadline in ((math.nextafter(.65, 0), 3), (.65, 1)):
        share = display.new_request_answer(estimate((1, 3, 7), (p, .8, .9)), "supported", show=display.SHARE)
        assert share["stated"]["within_days"] == deadline
    unverified = answer((.1, .2, .3, .4, .5), pending=(7, 30))
    assert unverified["kind"] == "no_estimate"
    for status in ("unsupported", "limited", "unavailable"):
        assert display.new_request_answer(None, status, show=display.SHARE)["kind"] == "no_estimate"
