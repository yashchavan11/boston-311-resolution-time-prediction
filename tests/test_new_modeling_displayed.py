"""The displayed duration of a new request: the words, the judgement of one request, the rule, and what may be written side by side.

Every request here is invented.
"""
import ast
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from b311.target import BIN_EDGES_DAYS
from benchmarks.new_modeling import displayed_duration as dd
from benchmarks.new_modeling import page_words
from benchmarks.new_modeling.page_words import in_ten, shown_duration

ROOT = Path(__file__).resolve().parents[1]
INF = float("inf")


# ---- the words ------------------------------------------------------------------------------------------------------------------

def segments(source: str) -> dict:
    out = {}
    for node in ast.parse(source).body:
        name = node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None
        if name:
            out[name] = ast.dump(node)
    return out


def test_the_words_are_the_products_own():
    """The copy is compared with the product's file at the commit it was taken from. Skipped where that branch was never fetched."""
    shown = subprocess.run(["git", "show", f"{page_words.SOURCE_COMMIT}:{page_words.SOURCE_FILE}"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    if shown.returncode != 0:
        pytest.skip(f"{page_words.SOURCE_BRANCH} at {page_words.SOURCE_COMMIT} is not in this clone")
    theirs, ours = segments(shown.stdout), segments((ROOT / "benchmarks" / "new_modeling" / "page_words.py").read_text(encoding="utf-8"))
    for name in page_words.COPIED:
        assert ours[name] == theirs[name], f"{name} is not what the product shows"


@pytest.mark.parametrize("days, words, stated", [
    (0.02, "under an hour", 1 / 24), (0.05, "about an hour", 1 / 24), (0.21, "about 5 hours", 5 / 24), (0.9, "about a day", 1.0), (1.4, "about a day", 1.0),
    (2.5, "about 3 days", 3.0), (14.0, "about 2 weeks", 14.0), (20.0, "about 3 weeks", 21.0), (29.0, "about a month", 30.0), (180.0, "about 6 months", 180.0)])
def test_a_duration_is_judged_by_the_number_a_reader_takes_from_the_words(days, words, stated):
    phrases, numbers = dd.in_words(np.array([days, np.nan]))
    assert phrases[0] == words and numbers[0] == pytest.approx(stated)
    assert phrases[1] is None and np.isnan(numbers[1])


def test_the_share_a_reader_takes_from_the_weekly_words():
    for p in np.linspace(0.0, 1.0, 401):
        said = float(dd.tenths_said(np.array([p]))[0])
        text = in_ten(float(p))
        expected = {"almost all": 0.975, "very few": 0.025, "about half": 0.5}.get(text)
        assert said == pytest.approx(expected if expected is not None else int(text.split()[1]) / 10.0), (p, text)


def test_a_typical_duration_looks_no_further_than_the_supported_horizon():
    edges = np.array(BIN_EDGES_DAYS, dtype=float)
    curve = np.interp(edges, [0.0, 21.0, 90.0], [0.0, 0.5, 0.9])                              # reaches one half on day 21, a point of the curve
    curves = np.vstack([curve, curve, curve])
    found = dd.typical_as_released(curves, np.array([14.0, 30.0, np.nan]))
    assert np.isnan(found[0]) and found[1] == pytest.approx(21.0) and np.isnan(found[2])


# ---- one request against what it was told ---------------------------------------------------------------------------------------

def test_a_request_is_judged_against_the_duration_it_was_given():
    #                 told 5 h: next morning | told 5 h: two days | told 4 d: day 2 | told 4 d: day 1 | told 4 d: day 9 | told 4 d: day 13 | told 4 d: never | told 4 d: watched 11 days
    stated = np.array([5 / 24, 5 / 24, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    closed = np.array([1.0, 2.0, 2.0, 1.0, 9.0, 13.0, INF, INF])
    watched = np.array([30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 30.0, 11.0])
    j = dd.judged(stated, closed, watched)
    assert j["known"].tolist() == [True] * 7 + [False]                                       # three times 4 days is 12: eleven days of watching cannot settle it
    assert j["about_then"].tolist()[:7] == [True, False, True, False, False, False, False]
    assert j["badly_late"].tolist()[:7] == [False, True, False, False, False, True, True]
    assert j["by_stated"].tolist()[:7] == [False, False, True, True, False, False, False]
    assert j["by_twice"].tolist()[:7] == [False, False, True, True, False, False, False] and j["by_three_times"].tolist()[4]
    assert dd.check_after(np.array([1 / 24, 0.5, 1.0, 10.0])).tolist() == pytest.approx([1 / 24 + 1.0, 1.5, 3.0, 30.0])


def test_whether_a_request_can_be_judged_never_depends_on_whether_it_closed():
    j = dd.judged(np.array([4.0, 4.0]), np.array([0.5, INF]), np.array([11.0, 11.0]))
    assert j["known"].tolist() == [False, False]                                             # the quick one is left out together with the slow one
    assert not dd.judged(np.array([np.nan]), np.array([1.0]), np.array([99.0]))["known"].iloc[0]


# ---- the rule -------------------------------------------------------------------------------------------------------------------

def test_the_declared_rule_is_the_one_in_the_header():
    d = dd.DECLARED
    assert (d.window_days, d.min_checked, d.middle_low, d.middle_high, d.about_then, d.badly_late, d.both_halves) == (56.0, 200, 0.40, 0.60, 0.50, 0.20, False)
    text = " ".join(dd.__doc__.split())
    for words in ("last eight weeks", "at least 200 of them", "between 40% and 60%", "at least half were closed about then", "at most one in five", "within 10 points of the share that closed"):
        assert words in text


@pytest.mark.parametrize("checked, middle, near, late, verdict", [
    (200, 0.50, 0.80, 0.10, dd.QUALIFIES), (199, 0.50, 0.80, 0.10, dd.TOO_FEW), (0, np.nan, np.nan, np.nan, dd.TOO_FEW), (500, 0.40, 0.50, 0.20, dd.QUALIFIES),
    (500, 0.39, 0.80, 0.10, dd.MIDDLE_OFF), (500, 0.61, 0.80, 0.10, dd.MIDDLE_OFF), (500, 0.50, 0.49, 0.10, dd.NOT_AS_READ), (500, 0.50, 0.70, 0.21, dd.BADLY_LATE)])
def test_the_first_condition_that_fails_is_the_verdict(checked, middle, near, late, verdict):
    assert dd.verdict_of({"checked": checked, "by_stated": middle, "about_then": near, "badly_late": late}, dd.DECLARED) == verdict


def invented(service: str, opened: str, stated: float, closed_after: float, watched: float, times: int) -> pd.DataFrame:
    frame = pd.concat([pd.DataFrame({"service": [service], "opened_utc": [pd.Timestamp(opened, tz="UTC")], "stated": [stated]}), dd.judged([stated], [closed_after], [watched])], axis=1)
    frame["settled_at"] = frame["opened_utc"] + pd.to_timedelta(dd.check_after(np.array([stated])), unit="D")
    return pd.concat([frame] * times, ignore_index=True)


def test_a_choice_uses_only_what_was_settled_by_then():
    good = [invented("Litter", "2026-09-01", 1.0, 0.5, 60.0, 110), invented("Litter", "2026-09-01", 1.0, 1.5, 60.0, 110)]        # half by the stated day, none badly late
    # A flood of badly late requests filed the day before the choice. Nobody could have known: their check falls after it.
    late = [invented("Litter", "2026-10-11", 1.0, INF, 60.0, 5000)]
    said = pd.concat(good + late, ignore_index=True)
    moment = pd.Timestamp("2026-10-12", tz="UTC")
    then = dd.choose(said, moment).set_index("service").loc["Litter"]
    assert then["checked"] == 220 and then["verdict"] == dd.QUALIFIES
    afterwards = dd.choose(said, pd.Timestamp("2026-10-20", tz="UTC")).set_index("service").loc["Litter"]
    assert afterwards["checked"] == 5220 and afterwards["verdict"] == dd.MIDDLE_OFF
    # And what was settled more than eight weeks before does not count either.
    assert dd.choose(said.iloc[:220], pd.Timestamp("2026-12-01", tz="UTC"))["verdict"].tolist() == [dd.TOO_FEW]


def test_holding_in_both_halves_is_stricter_than_holding_overall():
    quiet = [invented("Signs", "2026-08-25", 1.0, 0.5, 90.0, 300), invented("Signs", "2026-08-25", 1.0, 1.5, 90.0, 300)]
    slower = [invented("Signs", "2026-10-01", 1.0, 0.5, 60.0, 60), invented("Signs", "2026-10-01", 1.0, INF, 60.0, 60)]          # later on, half were badly late
    said, moment = pd.concat(quiet + slower, ignore_index=True), pd.Timestamp("2026-10-12", tz="UTC")
    assert dd.choose(said, moment)["verdict"].tolist() == [dd.QUALIFIES]
    assert dd.choose(said, moment, dd.VARIANTS["must hold in each half of the eight weeks"])["verdict"].tolist() == [dd.BADLY_LATE]


def test_the_weekly_sentence_holds_within_ten_points_and_needs_evidence():
    said, closed = np.full(200, 0.3), np.r_[np.ones(78), np.zeros(122)] > 0
    assert dd.weekly_verdict(said, closed, dd.DECLARED) == dd.HOLDS                              # said 30%, 39% happened
    assert dd.weekly_verdict(said, np.r_[np.ones(82), np.zeros(118)] > 0, dd.DECLARED) == dd.OFF  # 41% happened
    assert dd.weekly_verdict(said[:199], closed[:199], dd.DECLARED) == dd.TOO_FEW


def test_the_sharper_sentence_takes_the_shortest_time_by_which_most_are_said_to_close():
    chances = np.array([[0.90, 0.95, 0.97], [0.64, 0.80, 0.90], [0.20, 0.50, 0.66], [0.05, 0.10, 0.20], [0.65, 0.70, 0.75]])
    assert dd.sentence_days(chances).tolist() == [1.0, 3.0, 7.0, 7.0, 1.0]                       # where none reaches most, it is asked of the week
    assert dd.tenths_said(np.array([dd.MOST]))[0] == 0.7 and dd.tenths_said(np.array([dd.MOST - 1e-9]))[0] == 0.6


def test_the_strict_rule_holds_the_hour_to_the_hour():
    # Told "about 3 hours". Half close within 3 hours, most of the others the next morning: right to the day, wrong to the hour.
    told, closed = np.full(400, 3 / 24), np.r_[np.full(100, 0.5 / 24), np.full(100, 2 / 24), np.full(200, 20 / 24)]
    j = dd.judged(told, closed, np.full(400, 30.0))
    assert dd.verdict_of(dd.measures(j), dd.DECLARED) == dd.QUALIFIES                             # the first rule let it pass
    assert j["half_to_twice"].mean() == 0.25 and j["after_three_times"].mean() == 0.5 and dd.strict_verdict(j) == dd.NOT_AS_READ
    # Told "about 16 hours" and closed between 9 and 30 hours: right as an hour figure too.
    j = dd.judged(np.full(400, 16 / 24), np.r_[np.full(200, 12 / 24), np.full(200, 24 / 24)], np.full(400, 30.0))
    assert dd.strict_verdict(j) == dd.QUALIFIES and dd.strict_verdict(j.iloc[:150]) == dd.TOO_FEW
    text = " ".join(dd.__doc__.split())
    for words in ("was written down and committed before it was applied to any service", "at least half were closed between half and twice the stated time;", "with no allowance of a day"):
        assert words in text


# ---- what may be written side by side -------------------------------------------------------------------------------------------

def test_a_share_is_left_out_if_subtracting_it_from_another_gives_a_small_group():
    n = 400
    by_the_time, by_twice = np.arange(n) < 200, np.arange(n) < 205                               # five requests closed in between
    out = dd.safe_together({"by_the_time": by_the_time, "by_twice": by_twice})
    assert out["by_the_time"] == 0.5 and np.isnan(out["by_twice"])
    assert dd.safe_together({"by_the_time": by_the_time, "by_twice": np.arange(n) < 250})["by_twice"] == 0.625
    # Two groups that share nobody: what is left over is five requests.
    apart = dd.safe_together({"early": np.arange(n) < 200, "late": np.arange(n) >= 205})
    assert apart["early"] == 0.5 and np.isnan(apart["late"])
    # Two groups that cover everyone and overlap in five.
    cover = dd.safe_together({"a": np.arange(n) < 205, "b": np.arange(n) >= 200})
    assert not np.isnan(cover["a"]) and np.isnan(cover["b"])
    # The same share twice says nothing new, nobody is safe, and a small share is never written.
    assert dd.safe_together({"a": by_the_time, "b": by_the_time})["b"] == 0.5
    assert dd.safe_together({"nobody": np.zeros(n, dtype=bool)})["nobody"] == 0.0
    assert np.isnan(dd.safe_together({"three": np.arange(n) < 3})["three"]) and np.isnan(dd.safe_together({"few": np.ones(8, dtype=bool)})["few"])


def test_one_held_back_row_takes_a_second_with_it():
    table = pd.DataFrame({"model": ["m"] * 3, "checked": [900, 40, 300], "late": [0.2, np.nan, 0.1], "_late": [180, np.nan, 30]})
    out = dd.hold_back_a_second(table, ["late"], "checked", ["model"])
    assert out["late"].isna().tolist() == [False, True, True] and out["_late"].isna().tolist() == [False, True, True]
    two = table.assign(late=[0.2, np.nan, np.nan], _late=[180, np.nan, np.nan])
    assert dd.hold_back_a_second(two, ["late"], "checked", ["model"])["late"].isna().sum() == 2    # two are held back already
    whole = table.assign(late=[0.2, 0.5, 0.1], _late=[180, 20, 30])
    assert dd.hold_back_a_second(whole, ["late"], "checked", ["model"])["late"].isna().sum() == 0


# ---- what two tables give away together ----------------------------------------------------------------------------------------

from benchmarks.new_modeling.recoverable import Groups          # noqa: E402  (kept beside the tests that use it)


def written(counts, shares=None) -> pd.DataFrame:
    return pd.DataFrame({"requests": counts, "closed": shares if shares is not None else [0.5] * len(counts)})


def test_a_small_group_is_found_by_subtracting_one_table_from_another():
    """The case this check was written for: 73 requests were given some words, 71 of them stood in one group, and the two in the other were held back."""
    groups = Groups(200)
    whole = groups.add("words", "about 3 in 10", np.arange(73))
    first, second = groups.add("standing", "too few to check", np.arange(71)), groups.add("standing", "off", np.arange(71, 73))
    groups.as_written(written([73]), [whole], "requests")
    groups.as_written(written([71, "under 11"]), [first, second], "requests")
    found = groups.problems()
    assert len(found) == 1 and found[0].question is None and (found[0].whole, found[0].parts) == (whole, (first,))
    assert "words [about 3 in 10] minus standing [too few to check]" in str(found[0])
    assert "2" not in str(found[0]).split("minus")[1].replace("under 11", "")                    # the message does not say how many


def test_groups_that_fit_side_by_side_are_removed_together():
    groups = Groups(300)
    whole = groups.add("a", "all", np.arange(300))
    parts = [groups.add("b", "one", np.arange(150)), groups.add("b", "two", np.arange(150, 295)), groups.add("b", "three", np.arange(295, 300))]
    groups.as_written(written([300]), [whole], "requests")
    groups.as_written(written([150, 145, "under 11"]), parts, "requests")
    assert len(groups.problems()) == 1
    groups.as_written(written([150, "withheld", "under 11"]), parts, "requests")               # with a second one held back, 150 are left and nothing is given away
    assert groups.problems() == []


def test_a_small_answer_in_what_is_left_is_found_too():
    groups = Groups(100)
    answers = np.arange(100) < 53
    whole, part = groups.add("a", "all", np.arange(100), {"closed": answers}), groups.add("b", "most", np.arange(50), {"closed": answers[:50]})
    groups.as_written(written([100], [0.53]), [whole], "requests", {"closed": "closed"})
    groups.as_written(written([50], [1.0]), [part], "requests", {"closed": "closed"})
    assert [p.question for p in groups.problems()] == ["closed"]                                 # fifty are left, and three of them closed
    groups.as_written(written([50], [np.nan]), [part], "requests", {"closed": "closed"})
    assert groups.problems() == []


def test_the_later_table_gives_way_and_takes_a_second_row_with_it(tmp_path, monkeypatch):
    from benchmarks.new_modeling import fields
    from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, Table, count, share
    spec = Table({"name": KEY, "requests": COUNT, "_closed": count(part_of="requests"), "closed": share("requests", k="_closed"), "_group": OTHER})
    for name in ("first", "second"):
        monkeypatch.setitem(fields.REGISTRY, f"made_up/{name}.csv", spec)
    groups, closed = Groups(300), np.arange(300) % 2 == 0
    closed[250:300] = np.arange(50) < 3                                                          # the last fifty: three closed
    def row(table, name, members):
        return {"name": name, "requests": len(members), "_closed": int(closed[members].sum()), "closed": float(closed[members].mean()), "_group": groups.add(table, name, members, {"closed": closed[members]})}
    early = pd.DataFrame([row("first", "all", np.arange(300))])
    late = pd.DataFrame([row("second", "a", np.arange(150)), row("second", "b", np.arange(150, 250))])        # beside "all", a and b leave the last fifty, of whom three closed
    first = dd.publish(early, tmp_path / "made_up", "first", groups, "requests", {"closed": "closed"})
    second = dd.publish(late, tmp_path / "made_up", "second", groups, "requests", {"closed": "closed"}, within=[])
    assert float(first["closed"].iloc[0]) == round(closed.mean(), 2)                               # what was published first stays
    assert second["closed"].isna().all() and second["requests"].tolist() == [150, 100]           # the smaller one is held back, and a second one with it
    assert groups.problems() == []


def test_a_request_cannot_be_in_a_group_twice_and_every_row_needs_its_group():
    groups = Groups(10)
    with pytest.raises(ValueError):
        groups.add("a", "x", [1, 1])
    number = groups.add("a", "x", [1, 2])
    with pytest.raises(ValueError):
        groups.as_written(written([5, 6]), [number], "requests")


# Tables that publish a count of requests and are not compared with the others, and why.
NOT_COMPARED = {
    "displayed_duration": {"comparators": "counts of tens of thousands of requests known for two forecasts at once"},
    "target_dates": {name: "not requests of the new system's development table" for name in ("first_seen", "changed_between_copies", "legacy_by_year", "legacy_versions")},
}


@pytest.mark.parametrize("study, folder_name", [("displayed_duration", "folder"), ("target_dates", "FOLDER")])
def test_every_table_with_a_count_of_requests_takes_part_in_the_comparison(study, folder_name):
    """A table that publishes a count has to be written through ``publish``, which registers its groups. The exceptions are named above."""
    from benchmarks.new_modeling import fields
    source = (ROOT / "benchmarks" / "new_modeling" / f"{study}.py").read_text(encoding="utf-8")
    assert "groups.problems()" in source and "raise SmallGroupFound" in source
    seen = 0
    for key, table in fields.REGISTRY.items():
        folder, name = key.rsplit("/", 1)
        if folder != study:
            continue
        name, seen = name[: -len(".csv")], seen + 1
        has_count = any(f.kind == "count" and not column.startswith("_") for column, f in table.fields.items())
        assert (f'{folder_name}, "{name}", groups' in source) == (has_count and name not in NOT_COMPARED[study]), name
    assert seen >= 10


def test_an_empty_group_gives_nothing_away():
    groups = Groups(50)
    empty, whole = groups.add("a", "legacy", []), groups.add("a", "new", np.arange(50))
    groups.as_written(written([900, 50]), [empty, whole], "requests")
    assert groups.problems() == [] and groups.size(empty) == 0
