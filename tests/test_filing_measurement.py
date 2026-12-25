"""Invented default-path answers only, rendered in memory by the actual filing UI."""
import json
import math

import pandas as pd
import pytest

from b311.ops import filing_measurement as m
from b311.serving import display

AS_OF = pd.Timestamp("2026-11-09 17:00", tz="UTC")
OPEN = AS_OF - pd.Timedelta(days=12)
HIDDEN = dict.fromkeys(m.FIELDS, m.WITHHELD)


def example(mode, *, elapsed=None, outcome="open", hours=0, probabilities=(.7, .8, .9),
            supported=True, opened=OPEN):
    """Generate one displayed answer before deriving the independent outcome labels."""
    estimate = {
        "typical_days": hours / 24 if mode == "duration" else None,
        "closed_within": [{"days": d, "probability": p} for d, p in zip((1, 3, 7), probabilities)],
    }
    form = {"duration": display.DURATION, "frequency": display.SHARE}.get(mode, display.NO_NUMBER)
    ui = display.new_request_answer(estimate if supported else None, "supported" if supported else "limited", show=form)
    shown, stated = ui["shown"] or {}, ui["stated"] or {}
    actual = "duration" if shown else "frequency" if stated else "no_number"
    if elapsed is not None:
        outcome = "closed"
    labels = {f"y{h}": int(elapsed is not None and elapsed <= h)
              if opened + pd.Timedelta(days=h) < AS_OF and outcome != "unknown" else None for h in (1, 3, 7)}
    return {"opened_at": opened, "outcome_as_of": AS_OF, "policy_id": m.POLICY_ID, "initially_supported": supported,
            "mode": "unknown" if mode == "unknown" else actual, "duration_unit": shown.get("unit"),
            "duration_count": shown.get("count"), "within_days": stated.get("within_days"), "words": stated.get("text"),
            "outcome": outcome, "closed_days": elapsed, **labels}


def panel(*parts):
    frame = pd.DataFrame([row for n, row in parts for _ in range(n)])
    frame["match_key"] = [f"invented-unit-{i}" for i in range(len(frame))]
    return frame


def assess(frame, **changes):
    settings = {"outcome_as_of": AS_OF, "policy_id": m.POLICY_ID, "invented": True}
    return m.measure_filing(frame, **{**settings, **changes})


def frequent(day, count, other):
    # At the first two deadlines the remaining requests close later than
    # the chosen day but still within the week. Scoring y7 would be wrong.
    p = {1: (.7, .8, .9), 3: (.2, .7, .9), 7: (.1, .2, .3)}[day]
    return ((count, example("frequency", probabilities=p, elapsed=day / 2)),
            (other, example("frequency", probabilities=p, elapsed=day + 1 if day < 7 else None)))


def durations():
    return [(n, example("duration", elapsed=hr / 24)) for hr, n in
            ((.25, 100), (.75, 200), (1, 200), (1.5, 300), (2.5, 100))] + [
                (100, example("duration", outcome="handoff"))]


def test_mature_opportunity_coverage_and_literal_answers_are_not_model_support():
    frame = panel(*durations(), *frequent(1, 700, 300), *frequent(3, 700, 300), *frequent(7, 300, 700),
                  (1000, example("no_number")), (1000, example("no_number", supported=False)))
    saved = frame.copy()
    result = assess(frame)
    assert result == {
        "scope": "invented_only", "coverage_all": "60 to 70 percent", "coverage_initial": "70 to 90 percent",
        "within_factor_two": "within_reference", "late_after_three_times": "within_reference",
        "by_stated": "within_reference", "under_hour": "optimistic", "frequency": "within_words",
    }
    assert all(type(x) is str for x in result.values())
    assert all(key not in json.dumps(result) for key in ("match_key", "opened_at", "invented-unit", m.POLICY_ID))
    assert assess(frame.iloc[::-1]) == result
    pd.testing.assert_frame_equal(frame, saved)


def test_an_unknown_answer_widens_coverage_instead_of_counting_as_an_abstention():
    frame = panel(*frequent(1, 700, 300), (500, example("no_number")), (500, example("unknown")))
    result = assess(frame)
    assert result["coverage_all"] == result["coverage_initial"] == "40 to 80 percent"
    assert result["frequency"] == m.UNRESOLVED
    unresolved = assess(panel(*durations(), (1000, example("unknown"))))
    assert unresolved["within_factor_two"] == unresolved["late_after_three_times"] == m.UNRESOLVED


def test_longer_than_seven_days_and_handoffs_have_identical_weekly_outcomes():
    common = (700, example("frequency", elapsed=.5))
    handoff = assess(panel(common, (300, example("frequency", outcome="handoff"))))
    delayed = assess(panel(common, (300, example("frequency", elapsed=8))))
    late_without_time = assess(panel(common, (300, example("frequency", outcome="closed"))))
    assert handoff == delayed == late_without_time and delayed["frequency"] == "within_words"


def test_a_changed_display_threshold_invalidates_the_comparison(monkeypatch):
    rows = panel(*frequent(1, 700, 300))
    monkeypatch.setattr(display, "SHARE_FROM", .6)
    assert assess(rows) == HIDDEN


def test_each_phrase_is_judged_at_its_advertised_deadline_without_cancellation():
    result = assess(panel(*frequent(1, 500, 500), *frequent(3, 900, 100)))
    assert result["frequency"] == "both_directions"
    assert assess(panel(*frequent(1, 400, 600)))["frequency"] == "some_optimistic"
    assert assess(panel(*frequent(3, 800, 200)))["frequency"] == "some_conservative"
    assert assess(panel(*frequent(1, 650, 350)))["frequency"] == m.UNRESOLVED


def test_missing_follow_up_and_unobserved_long_duration_are_unresolved_even_with_early_exits():
    observed = panel(*durations(), *frequent(1, 700, 300), (500, example("frequency", outcome="unknown")),
                     (1000, example("duration", hours=72, elapsed=0)))
    result = assess(observed)
    assert result["frequency"] == m.UNRESOLVED
    assert result["within_factor_two"] == result["late_after_three_times"] == result["by_stated"] == m.UNRESOLVED
    late = panel((500, example("duration", elapsed=.25 / 24)), (500, example("duration", outcome="open")))
    assert assess(late)["late_after_three_times"] == "optimistic"
    unknown = panel(*durations(), (1000, example("duration", outcome="unknown")))
    assert assess(unknown)["within_factor_two"] == m.UNRESOLVED


def test_maturity_depends_on_observation_time_not_early_outcome():
    rest = (*frequent(1, 700, 300), (500, example("no_number")))
    at_cutoff = example("frequency", elapsed=0, opened=AS_OF - pd.Timedelta(days=7))
    early = example("frequency", elapsed=0, opened=AS_OF - pd.Timedelta(hours=1))
    assert assess(panel(*rest, (1000, at_cutoff), (1000, early))) == assess(panel(*rest))
    assert assess(panel((2000, early))) == HIDDEN
    forged = panel(*rest, (1000, {**at_cutoff, "y7": 1}))
    assert assess(forged) == HIDDEN
    just_mature = example("frequency", elapsed=0, opened=at_cutoff["opened_at"] - pd.Timedelta(nanoseconds=1))
    assert assess(panel(*rest, (2000, just_mature)))["frequency"] == "some_conservative"


@pytest.mark.parametrize("start,end,mature", [
    ("2026-03-07 08:30", "2026-03-14 08:30", False),
    ("2026-10-31 08:30", "2026-11-07 08:30", True),
])
def test_seven_boston_calendar_days_are_not_always_seven_elapsed_days(start, end, mature):
    rows = panel(*frequent(1, 700, 300))
    rows["opened_at"] = pd.Timestamp(start, tz="America/New_York").tz_convert("UTC")
    cutoff = pd.Timestamp(end, tz="America/New_York").tz_convert("UTC")
    rows["outcome_as_of"] = cutoff
    if not mature:
        rows["y7"] = None
    result = assess(rows, outcome_as_of=cutoff)
    assert result["frequency"] == ("within_words" if mature else m.WITHHELD)


def test_exact_duration_edges_for_half_double_triple_and_under_an_hour():
    def events(hour):
        row = m._Opportunity(True, "duration", 0, None, None, hour / 24)
        return m._duration_events(row)

    assert events(.5) == (False, False, True, True)
    assert events(1) == (True, False, True, False)
    assert events(2) == (True, False, False, False)
    assert events(3) == (False, False, False, False)
    assert events(math.nextafter(3.0, math.inf)) == (False, True, False, False)


@pytest.mark.parametrize("day", [1, 3, 7])
def test_adjacent_floats_do_not_move_closure_onto_an_elapsed_deadline(day):
    for elapsed in (math.nextafter(day, 0), float(day), math.nextafter(day, math.inf)):
        case = example("no_number", elapsed=elapsed)
        frame = panel((300, case))
        assert assess(frame)["scope"] == "invented_only"
        frame.loc[0, f"y{day}"] = 1 - case[f"y{day}"]
        assert assess(frame) == HIDDEN


@pytest.mark.parametrize("field,value", [
    ("y1", True), ("y3", 0.5), ("y7", None), ("y1", "1"), ("y1", math.nan), ("y3", math.inf),
    ("y1", math.nextafter(1, 0)), ("y1", 0), ("closed_days", -1e-20), ("closed_days", math.inf),
    ("closed_days", math.nan), ("closed_days", 12), ("closed_days", True), ("outcome", "unknown"),
    ("outcome", "handoff"), ("mode", "unknown"), ("within_days", True), ("within_days", 30),
    ("words", "about half"), ("words", "unapproved"), ("duration_count", 1), ("initially_supported", False),
    ("initially_supported", 1), ("opened_at", AS_OF), ("opened_at", OPEN.tz_localize(None)),
    ("outcome_as_of", AS_OF - pd.Timedelta(minutes=1)), ("policy_id", "new"), ("match_key", "other"),
])
def test_malformed_mixed_or_unverified_rows_withhold_every_field(field, value, capsys):
    rows = panel(*frequent(1, 700, 300)).astype(object)
    rows.at[0, field] = value
    assert assess(rows) == HIDDEN
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("unit,count", [("hour", -1), ("hour", 20), ("hour", math.inf), ("day", 0),
                                         ("day", 1.5), ("day", 14), ("week", 1), ("week", 3), ("month", 1)])
def test_only_supported_display_duration_steps_can_be_scored(unit, count):
    frame = panel(*durations()).astype(object)
    frame.at[0, "duration_unit"], frame.at[0, "duration_count"] = unit, count
    assert assess(frame) == HIDDEN


def test_no_implicit_opt_in_overlaps_new_fields_or_mutable_vintages():
    rows = panel(*frequent(1, 700, 300))
    assert m.measure_filing(rows, policy_id=m.POLICY_ID, outcome_as_of=AS_OF) == HIDDEN
    assert assess(rows, invented=1) == HIDDEN
    assert assess(rows, outcome_as_of=AS_OF + pd.Timedelta(days=1)) == HIDDEN
    assert assess(rows, policy_id="changed") == HIDDEN
    assert assess(rows, prior_match_keys={"invented-unit-500"}) == HIDDEN
    assert assess(pd.concat([rows, rows.iloc[:1]])) == HIDDEN
    assert assess(rows.assign(y30=1)) == HIDDEN
    assert assess(rows.drop(columns="y3")) == HIDDEN
    assert assess(pd.concat([rows, rows[["y7"]]], axis=1)) == HIDDEN


def test_a_small_split_cannot_be_resolved_from_a_parent_band_or_a_second_frequency_group():
    sparse = panel(*frequent(1, 700, 300), (7, example("frequency", probabilities=(.1, .2, .3))))
    assert assess(sparse)["frequency"] == m.WITHHELD
    hidden = panel(*frequent(1, 700, 300), (7, example("no_number")))
    assert assess(hidden)["coverage_all"] == m.WITHHELD
    mixed = panel(*frequent(1, 700, 300), (600, example("no_number")), (7, example("no_number", supported=False)))
    assert assess(mixed)["coverage_initial"] == m.WITHHELD
    tiny_event = panel(*frequent(3, 7, 993))
    assert assess(tiny_event)["frequency"] == m.WITHHELD
    missing = panel(*frequent(3, 700, 300), (7, example("frequency", probabilities=(.2, .7, .9), outcome="unknown")))
    assert assess(missing)["frequency"] == m.WITHHELD
