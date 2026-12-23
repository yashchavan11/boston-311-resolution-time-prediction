"""The prospective evaluation: its measures, its guard against the reserved period, its run-once log, and one run end to end.

Every case here is invented (three made-up services over four and a half months of 2026). The end-to-end run uses
real counting curves on those cases and stands in for the trees with curves that need no fitting.
"""
import json

import numpy as np
import pandas as pd
import pytest

from b311.config import FINAL_HOLDOUT_START
from benchmarks.request_signals import common, report_fields
from benchmarks.request_signals.baselines import supportable_status
from benchmarks.request_signals.prospective import evaluate, measures, recipes
from tests.test_request_signals_counting import END, build, make_rows

WINDOW = evaluate.Window(pd.Timestamp("2026-08-31 00:00:00"), pd.Timestamp("2026-09-27 23:59:59"), END, "four invented weeks")


@pytest.fixture(scope="module")
def prep(tmp_path_factory):
    return build(tmp_path_factory.mktemp("prospective"), make_rows())


@pytest.fixture(scope="module")
def setup(prep):
    opened = pd.to_datetime(prep.cases["opened_at"])
    rows = np.flatnonzero(((opened >= WINDOW.first) & (opened <= WINDOW.last)).to_numpy())
    rng = np.random.default_rng(0)
    has_point = rng.random(len(prep.cases)) > 0.05
    inside = rng.random(len(prep.cases)) < 0.2
    where = recipes.place_code(has_point, inside)
    counting = recipes.counting_curves(prep, rows, where)
    forecasts = recipes.assemble(counting, counting["reference"], counting["simple_primary"], counting["place_primary"])      # stand-ins for the three sets of trees
    forecasts.seconds = {"an invented step": 1.0}
    return rows, where, forecasts


# ---- measures ---------------------------------------------------------------------------------------------------------------

def test_the_paired_comparison_is_the_one_the_research_used_all_along():
    rng = np.random.default_rng(1)
    opened = pd.Series(pd.date_range("2026-08-31", periods=4000, freq="15min"))
    a, b = rng.random(4000), rng.random(4000) + 0.02
    mine = measures.paired(a, b, opened)
    theirs = common.paired_weighted(a, b, np.ones(4000), opened)
    for name in ("difference_pct", "ci_low_pct", "ci_high_pct"):
        assert mine[name] == pytest.approx(theirs[name])
    assert mine["comparator_score"] == pytest.approx(b.mean()) and mine["challenger_score"] == pytest.approx(a.mean())
    assert 0.0 <= mine["share_of_resamples_not_better"] <= 1.0 and mine["weeks"] == theirs["n_blocks"]


def test_a_challenger_that_is_always_better_is_never_not_better_and_one_that_is_worse_always_is():
    opened = pd.Series(pd.date_range("2026-08-31", periods=2000, freq="30min"))
    base = np.full(2000, 0.2)
    assert measures.paired(base - 0.01, base, opened)["share_of_resamples_not_better"] == 0.0
    assert measures.paired(base + 0.01, base, opened)["share_of_resamples_not_better"] == 1.0


def resamples_with(not_better: int, n: int = 2000) -> np.ndarray:
    """Invented resampled differences: the challenger is better in all but ``not_better`` of them."""
    diffs = np.full(n, -1.0)
    diffs[:not_better] = 1.0
    return diffs


def test_one_test_alone_is_the_protocol_s_95_percent_interval():
    assert measures.holm({"a": resamples_with(50)})["a"]["passes"] is True             # not better in 2.5% of 2,000 resamples: the upper end of the 95% interval is still below zero
    assert measures.holm({"a": resamples_with(51)})["a"]["passes"] is False
    assert measures.holm({"a": resamples_with(80)})["a"]["passes"] is False            # not better in 4% of resamples: a one-sided 5% rule would have let this through
    assert measures.holm({"a": resamples_with(0)})["a"]["interval_coverage_after_correction"] == pytest.approx(0.95)


def test_holm_widens_the_interval_for_each_earlier_rank_and_stops_at_the_first_failure():
    out = measures.holm({"a": resamples_with(0), "b": resamples_with(12), "c": resamples_with(16), "d": resamples_with(24), "e": resamples_with(60)})
    assert [out[n]["holm_rank"] for n in "abcde"] == [1, 2, 3, 4, 5]
    assert [out[n]["interval_coverage_after_correction"] for n in "abcde"] == pytest.approx([0.99, 0.9875, 1 - 0.05 / 3, 0.975, 0.95])
    assert [out[n]["passes"] for n in "abcde"] == [True, True, True, True, False]
    one_more = measures.holm({"a": resamples_with(0), "b": resamples_with(13), "c": resamples_with(16), "d": resamples_with(24), "e": resamples_with(40)})
    assert [one_more[n]["passes"] for n in "abcde"] == [True, False, False, False, False]      # c, d and e are inside their own intervals and still fail: b failed first
    for verdict in out.values():
        assert verdict["corrected_low"] <= verdict["corrected_high"]


def test_a_test_that_cannot_be_run_stays_in_the_family_and_blocks_nobody():
    alone = measures.holm({"a": resamples_with(20)})
    with_two_missing = measures.holm({"a": resamples_with(20), "x": None, "y": None})
    assert alone["a"]["passes"] is True and with_two_missing["a"]["passes"] is False            # 20 is fine for one test, and too many for the first of three
    out = measures.holm({"x": None, "a": resamples_with(0), "b": resamples_with(20)})
    assert [out[n]["holm_rank"] for n in "abx"] == [1, 2, 3] and [out[n]["passes"] for n in "abx"] == [True, True, False]
    assert out["a"]["interval_coverage_after_correction"] == pytest.approx(1 - 0.05 / 3)


def test_first_sight_is_the_development_study_s_definition():
    from benchmarks.request_signals import horizons
    opened = pd.Series(pd.to_datetime(["2026-10-05 08:29:00", "2026-10-05 08:31:00", "2026-10-05 23:59:00", "2026-11-01 01:30:00", "2026-03-08 03:10:00"]))
    np.testing.assert_allclose(measures.hours_to_first_sight(opened), horizons.hours_to_first_sight(opened))
    assert measures.hours_to_first_sight(opened)[:2] == pytest.approx([1 + 19 / 60, 25 + 17 / 60])


def test_who_is_supportable_does_not_depend_on_where_the_table_ends(prep):
    mine = measures.status_at_filing(prep, pd.Timestamp(prep.development_end), month_old=False)
    assert (mine == supportable_status(prep)).all()
    answered = measures.status_at_filing(prep, pd.Timestamp(prep.development_end), month_old=True)
    assert (answered == common.request_status(prep)).all()


def test_a_missing_point_is_its_own_group():
    assert recipes.place_code([True, True, False, False], [False, True, True, False]).tolist() == [0, 1, 2, 2]


def test_the_operational_inputs_are_the_ten_of_the_protocol_in_their_order(prep):
    from benchmarks.request_signals import tree_challenger
    assert recipes.OPERATIONAL_INPUTS == tree_challenger.VARIANTS["all_city_file"]
    n = len(prep.cases)
    extra = recipes.extra_inputs(prep, np.ones(n, dtype=bool), np.zeros(n, dtype=bool))
    assert list(extra.columns) == recipes.OPERATIONAL_INPUTS and len(extra) == n


def test_the_counting_recipes_are_the_calls_the_experiments_made(prep, setup):
    from benchmarks.request_signals.counting import Level, Replay
    from b311.features import daily_cutoffs
    rows, where, forecasts = setup
    opened = prep.cases["opened_at"].iloc[rows]
    replay = Replay(prep, rows, daily_cutoffs(opened.min() - pd.Timedelta(days=2), opened.max() + pd.Timedelta(days=1)))
    place = Level("place", where, 3)
    assert recipes.same_as(forecasts.long["simple_primary"], replay.nested([], recent_half_life=28.0, recent_strength=200.0))
    assert recipes.same_as(forecasts.long["place"], replay.nested([place], recent_half_life=28.0, recent_strength=200.0))
    assert recipes.same_as(forecasts.short["place"], replay.nested([place, replay.day_kind_level(), replay.part_of_day_level(), replay.column_level("neighborhood", prep.cases["neighborhood"])]))
    assert recipes.same_as(forecasts.long["released_blend"], (replay.nested([replay.slot_level()]) + forecasts.long["reference"]) / 2)
    assert forecasts.curve("place", 8 / 24) is forecasts.short["place"] and forecasts.curve("place", 1.0) is forecasts.long["place"]
    assert forecasts.curve("simple_8h", 8 / 24) is forecasts.long["simple_8h"]


# ---- the guard ----------------------------------------------------------------------------------------------------------------------

def test_a_window_in_development_is_a_rehearsal(prep):
    assert evaluate.guard(WINDOW, prep) == "rehearsal"


@pytest.mark.parametrize("first, last", [("2026-11-23", "2026-12-20"), ("2026-11-09", "2026-11-29"), ("2026-12-14", "2027-01-10"), ("2026-12-28", "2027-02-14"),
                                         ("2026-12-21", "2027-02-21")])
def test_a_window_that_touches_the_reserved_period_or_is_not_the_protocol_s_own_is_refused(prep, first, last):
    window = evaluate.Window(pd.Timestamp(first), pd.Timestamp(last + " 23:59:59"), pd.Timestamp("2027-03-02 08:30"))
    with pytest.raises(evaluate.NotScorable):
        evaluate.guard(window, prep)


def test_the_protocol_s_window_needs_a_table_that_reaches_the_evaluation_date(prep):
    with pytest.raises(evaluate.NotScorable, match="2 March 2027|02 March 2027"):
        evaluate.guard(evaluate.PROTOCOL, prep)
    assert (evaluate.PROTOCOL.last.normalize() - evaluate.PROTOCOL.first.normalize()).days + 1 == 56
    assert evaluate.PROTOCOL.first > FINAL_HOLDOUT_START + pd.Timedelta(days=30)


def test_the_nine_tests_are_the_protocol_s():
    assert [t.name for t in evaluate.TESTS] == ["T1", "T2", "T3 Dead Animal General", "T3 Overflowing Trash", "T3 Litter & Debris", "T4", "T5", "T6", "T7"]
    by = {t.name: t for t in evaluate.TESTS}
    assert (by["T1"].challenger, by["T1"].comparator, by["T1"].question, by["T1"].population) == ("place", "simple_primary", "primary", "supportable")
    assert (by["T2"].challenger, by["T2"].comparator, by["T2"].population) == ("place_in_blend", "released_blend", "answered")
    assert (by["T4"].challenger, by["T4"].comparator, by["T4"].question) == ("simple_8h", "reference", "8 hours")
    assert (by["T5"].challenger, by["T5"].comparator, by["T5"].question) == ("released_blend", "simple_8h", "8 hours")
    assert (by["T6"].challenger, by["T6"].comparator) == ("released_blend", "simple_primary")
    assert (by["T7"].challenger, by["T7"].comparator) == ("operational_blend", "released_refit")


# ---- one run, end to end --------------------------------------------------------------------------------------------------------------

@pytest.fixture()
def few_needed(monkeypatch):
    monkeypatch.setattr(evaluate, "MIN_SUPPORTABLE", 100)


EXTRAS = ("days.csv", "copies_against_the_final_file.csv")
VALID = {"same_day_copies": 28, "days_in_the_window": 28, "channel_change_within_the_limit": True}


def invented_extras():
    days = pd.DataFrame({"day": ["2026-08-31", "2026-09-01", "2026-09-02"], "city_published": ["yes", "no", "yes"], "same_day_copy": ["yes", "no", "yes"],
                         "schema": ["as expected", "no copy", "additional columns ignored"], "checks_that_day": [5, 5, 4], "requests_filed": [40, 38, 7]})
    changed = pd.DataFrame({"field": ["assigned_team", "report_source"], "cases_compared": [900, 900], "cases_that_differ": [14, 3]})
    return {"days": days, "copies_against_the_final_file": changed}


def test_a_run_writes_every_table_under_the_rule_and_a_report(tmp_path, prep, setup, few_needed):
    rows, where, forecasts = setup
    summary = evaluate.run(prep, WINDOW, forecasts, where, rows, tmp_path / "prospective", validity=VALID, extras=invented_extras())
    folder = tmp_path / "prospective"
    names = sorted(p.name for p in folder.iterdir())
    assert names == sorted(list(report_fields.EVALUATION) + ["report.md"])
    days = pd.read_csv(folder / "days.csv", dtype="object")
    assert days["requests_filed"].tolist() == ["40", "38", "under 11"]                                      # the rule reaches the tables about the daily copies too
    assert pd.read_csv(folder / "copies_against_the_final_file.csv", dtype="object")["cases_that_differ"].tolist() == ["14", "under 11"]
    for name, spec in report_fields.EVALUATION.items():
        content = pd.read_csv(folder / name, dtype="object", keep_default_na=False, na_values=[""]) if name.endswith(".csv") else report_fields.json_frame(json.loads((folder / name).read_text(encoding="utf-8")))
        assert report_fields.check(name, content, {name: spec}) == [], name
        assert not [c for c in content.columns if str(c).split(".")[-1].startswith("_")], name         # no helper column is written
    assert summary["mode"] == "rehearsal" and summary["enough_requests_for_the_tests"] and summary["validity"]["t7_valid"] is True
    assert summary["promotion"].startswith("none") and set(summary["tolerances_hold"]) == set(recipes.SCORED)
    tests = pd.read_csv(folder / "tests.csv")
    assert len(tests) == 9 and set(tests["test"]) == {t.name for t in evaluate.TESTS}
    assert sorted(tests["holm_rank"]) == list(range(1, 10))                                                  # all nine are in one family
    t1 = tests.set_index("test").loc["T1"]
    assert 0.95 <= t1["interval_coverage_after_correction"] <= 1 - 0.05 / 9 + 1e-9 and t1["status"] == "tested"
    passing = tests[tests["passes"].astype(str) == "True"]
    assert (passing["corrected_high_pct"] < 0).all() and (tests["corrected_low_pct"].dropna() <= tests["ci_low_pct"][tests["corrected_low_pct"].notna()] + 1e-9).all()
    by_population = pd.read_csv(folder / "differences_by_population.csv")
    assert len(by_population) == 27 and by_population["is_the_tested_population"].sum() == 9
    tested = by_population[by_population["is_the_tested_population"]].set_index("test")["difference_pct"]
    np.testing.assert_allclose(tested.reindex(tests["test"]).to_numpy(dtype=float), tests["difference_pct"].to_numpy(dtype=float), rtol=1e-9, equal_nan=True)
    facts = pd.read_csv(folder / "eight_hours.csv")
    assert len(facts) == 6 and facts["fact"].str.contains("already closed or handed off").any()
    text = (folder / "report.md").read_text(encoding="utf-8")
    assert "rehearsal on development requests" in text and "## The nine tests" in text and "promotes nothing" in text and "BCS-" not in text
    assert "## Days that were not ordinary" in text and "1 of the 3 days listed were ordinary" in text and "## Tolerances, recipe by recipe" in text
    assert "- City published: no; same-day copy: no; columns: no copy. 2026-09-01" in text
    assert "## The 8-hour question" in text and "already closed or handed off when the daily file first shows it" in text
    assert "held back to held back" not in text


def test_a_run_without_tables_about_daily_copies_writes_the_rest(tmp_path, prep, setup, few_needed):
    rows, where, forecasts = setup
    evaluate.run(prep, WINDOW, forecasts, where, rows, tmp_path / "prospective", validity=VALID)
    assert sorted(p.name for p in (tmp_path / "prospective").iterdir()) == sorted([n for n in report_fields.EVALUATION if n not in EXTRAS] + ["report.md"])


def test_requests_filed_after_96_hours_without_a_file_are_counted_and_not_scored(tmp_path, prep, setup, few_needed):
    rows, where, forecasts = setup
    opened = pd.to_datetime(prep.cases["opened_at"].iloc[rows]).reset_index(drop=True)
    stale = ((opened >= "2026-09-07") & (opened < "2026-09-09")).to_numpy()
    assert 20 < stale.sum() < len(rows) / 2
    plain = evaluate.run(prep, WINDOW, forecasts, where, rows, tmp_path / "plain", validity=VALID)
    with_gap = evaluate.run(prep, WINDOW, forecasts, where, rows, tmp_path / "gap", validity=VALID, not_answered=stale)
    assert with_gap["requests_in_the_window"] == plain["requests_in_the_window"]                             # nobody is dropped without a trace
    assert with_gap["supportable_with_all_three_answers"] < plain["supportable_with_all_three_answers"]
    coverage = pd.read_csv(tmp_path / "gap" / "coverage.csv")
    assert coverage["share_filed_after_96_hours_without_a_file"].max() > 0.1 and (pd.read_csv(tmp_path / "plain" / "coverage.csv")["share_filed_after_96_hours_without_a_file"] == 0).all()
    scores = pd.read_csv(tmp_path / "gap" / "scores.csv").set_index(["population", "question", "recipe"])["requests"]
    base = pd.read_csv(tmp_path / "plain" / "scores.csv").set_index(["population", "question", "recipe"])["requests"]
    assert scores[("supportable", "primary", "reference")] < base[("supportable", "primary", "reference")]
    assert scores[("all", "primary", "reference")] == base[("all", "primary", "reference")]


def test_without_enough_requests_no_test_is_run_and_the_report_says_so(tmp_path, prep, setup):
    rows, where, forecasts = setup
    summary = evaluate.run(prep, WINDOW, forecasts, where, rows, tmp_path / "prospective")
    assert summary["enough_requests_for_the_tests"] is False and summary["tests_passed"] == []
    tests = pd.read_csv(tmp_path / "prospective" / "tests.csv")
    assert (tests["status"] == "not run: fewer than 3,000 supportable requests").all() and "difference_pct" not in tests.columns
    assert (tests["passes"].astype(str) == "False").all()
    text = (tmp_path / "prospective" / "report.md").read_text(encoding="utf-8")
    assert "No test was run" in text and text.count("| not computed | not computed | not computed | not run: fewer than 3,000 supportable requests |") == 9


def test_t7_is_not_valid_without_enough_same_day_copies_or_with_a_channel_that_changes(tmp_path, prep, setup, few_needed):
    rows, where, forecasts = setup
    valid_run = pd.read_csv(_run(tmp_path / "valid", prep, setup, VALID) / "tests.csv").set_index("test")
    for number, validity in enumerate(({"same_day_copies": 27, "channel_change_within_the_limit": True}, {"same_day_copies": 56, "channel_change_within_the_limit": False},
                                       {"same_day_copies": 56}, {"same_day_copies": 56, "channel_change_within_the_limit": "not checked"}, {})):
        folder = tmp_path / f"case{number}"
        summary = evaluate.run(prep, WINDOW, forecasts, where, rows, folder, validity=validity)
        assert summary["validity"]["t7_valid"] is False and "T7" not in summary["tests_passed"]
        tests = pd.read_csv(folder / "tests.csv").set_index("test")
        assert tests.loc["T7", "status"].startswith("not valid") and str(tests.loc["T7", "passes"]) == "False"
        assert tests.loc["T7", "holm_rank"] == 9 and pd.isna(tests.loc["T7", "corrected_high_pct"])           # it is ordered last and draws no conclusion
        assert tests.loc["T7", "difference_pct"] == pytest.approx(valid_run.loc["T7", "difference_pct"])      # its number is still shown, labelled
        report_row = [line for line in (folder / "report.md").read_text(encoding="utf-8").splitlines() if line.startswith("| T7 |")][0]
        assert "| not tested | not valid" in report_row
        assert tests.loc["T1", "status"] == "tested"
        others = [name for name in tests.index if name != "T7"]
        assert (tests.loc[others, "interval_coverage_after_correction"] >= valid_run.loc[others, "interval_coverage_after_correction"] - 1e-12).all()   # nobody is judged more gently


def _run(folder, prep, setup, validity):
    rows, where, forecasts = setup
    evaluate.run(prep, WINDOW, forecasts, where, rows, folder, validity=validity)
    return folder


def test_a_request_outside_the_window_cannot_be_scored(tmp_path, prep, setup):
    rows, where, forecasts = setup
    opened = pd.to_datetime(prep.cases["opened_at"])
    outside = np.flatnonzero((opened < WINDOW.first).to_numpy())[:1]
    with pytest.raises(evaluate.NotScorable, match="outside the window"):
        evaluate.run(prep, WINDOW, forecasts, where, np.concatenate([outside, rows[1:]]), tmp_path / "x")


# ---- the run-once log ---------------------------------------------------------------------------------------------------------------------

def test_a_run_is_recorded_as_started_then_completed_with_a_hash_of_every_file(tmp_path, prep, setup, few_needed):
    rows, where, forecasts = setup
    folder = tmp_path / "prospective"
    done = evaluate.carry_out(folder, {"window": "invented"}, lambda: evaluate.run(prep, WINDOW, forecasts, where, rows, folder))
    assert done["run_number"] == 1
    log = evaluate.Log(folder)
    assert log.state()["state"] == "completed"
    record = log.verified()
    assert set(record["files"]) == (set(report_fields.EVALUATION) - set(EXTRAS)) | {"report.md"} and record["decision"]["promotion"].startswith("none")
    lines = [json.loads(l) for l in log.path.read_text(encoding="utf-8").splitlines()]
    assert [l["event"] for l in lines] == ["started", "completed"]


def test_a_second_run_needs_a_written_reason(tmp_path, prep, setup, few_needed):
    rows, where, forecasts = setup
    folder = tmp_path / "prospective"
    work = lambda: evaluate.run(prep, WINDOW, forecasts, where, rows, folder)
    evaluate.carry_out(folder, {"window": "invented"}, work)
    with pytest.raises(ValueError, match="written reason"):
        evaluate.carry_out(folder, {"window": "invented"}, work)
    again = evaluate.carry_out(folder, {"window": "invented"}, work, rerun_reason="an invented reason, written down")
    assert again["run_number"] == 2
    events = [json.loads(l) for l in evaluate.Log(folder).path.read_text(encoding="utf-8").splitlines()]
    assert events[2]["rerun_reason"] == "an invented reason, written down"


def test_a_run_that_stops_is_on_record_as_failed_and_is_not_a_result(tmp_path):
    folder = tmp_path / "prospective"

    def broken():
        (folder / "tests.csv").write_text("half,a,table\n", encoding="utf-8")
        raise RuntimeError("the runner was taken away")

    with pytest.raises(RuntimeError, match="taken away"):
        evaluate.carry_out(folder, {"window": "invented"}, broken)
    log = evaluate.Log(folder)
    assert log.state()["state"] == "failed"
    with pytest.raises(Exception, match="failed"):
        log.verified()
    with pytest.raises(ValueError, match="written reason"):                       # even after a failure, the next run has to say why it runs
        evaluate.carry_out(folder, {"window": "invented"}, lambda: {})


def test_a_run_that_was_started_and_never_finished_is_not_a_result(tmp_path):
    log = evaluate.Log(tmp_path)
    log.start({"window": "invented"})
    assert log.state()["state"] == "started"
    with pytest.raises(Exception, match="did not finish"):
        log.verified()


def test_a_result_file_changed_after_the_run_is_noticed(tmp_path, prep, setup, few_needed):
    rows, where, forecasts = setup
    folder = tmp_path / "prospective"
    evaluate.carry_out(folder, {"window": "invented"}, lambda: evaluate.run(prep, WINDOW, forecasts, where, rows, folder))
    (folder / "thresholds.csv").write_text((folder / "thresholds.csv").read_text(encoding="utf-8").replace("False", "True"), encoding="utf-8")
    with pytest.raises(Exception, match="has changed"):
        evaluate.Log(folder).verified()
    (folder / "scores.csv").unlink()
    with pytest.raises(Exception, match="missing|changed"):
        evaluate.Log(folder).verified()
