"""O1 wording, time-block inference and joint disclosure tests on invented observations."""
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from benchmarks.open_landmarks import replay as r, reporting as rep, run
from benchmarks.request_signals import open_screens, report_fields as rf


def example():
    rows = []
    for age in [12, 48, 168, 336]:
        for week in range(13):
            for rule, n, chance in [(0, 70, np.nan), (3, 65, np.nan), (6, 75, 0.5), (7, 25, 0.2),
                                     (9, 100, 0.13), (9, 90, 0.27), (9, 60, 0.61)]:
                for i in range(n):
                    nearest = r.rounded(chance) if rule == 9 else -1
                    tenth = min(3, nearest) if age >= 168 else nearest
                    peer = 2 if rule >= 6 else 0
                    actual = ((i + week) % 10 < {1: 1, 3: 3, 6: 8}.get(nearest, 2))
                    rows.append((age, week, rule > 0, actual and rule > 0, rule, peer, peer,
                                 chance, tenth, nearest, tenth < nearest))
    return r.Observations(*(np.array(col) for col in zip(*rows)))


def test_uncapped_band_is_not_the_circular_test_applied_to_the_observation():
    assert open_screens.weekly_sentence(0.80, 7) == r.phrase(3)
    assert rep.agreement(3, 0.80, 0.75, 0.85) == ("too low", "too low")
    assert rep.agreement(3, 0.34, 0.29, 0.37) == ("inside", "overlaps")
    assert rep.agreement(3, 0.35, 0.35, 0.38) == ("too low", "too low")
    assert rep.agreement(3, 0.25, 0.25, 0.34) == ("inside", "inside")
    assert rep.agreement(3, 0.23, 0.20, 0.24) == ("too high", "too high")
    assert rep.agreement(0, 0.05, 0.04, 0.06) == ("too low", "overlaps")


def test_scoring_proxy_for_very_few_is_not_a_displayed_number():
    assert [r.rounded(p) for p in [0, 0.049, 0.05, 0.149, 0.15, 0.95, 1]] == [0, 0, 1, 1, 2, 10, 10]
    assert np.allclose(r.value(np.array([0, 1, 3, 10])), [0.025, 0.1, 0.3, 1])
    assert r.phrase(0).startswith("Very few") and "0.025" not in r.phrase(0)


def test_intervals_use_whole_filing_weeks_and_refuse_small_or_short_panels():
    week = np.repeat(np.arange(13), 100)
    series = (week % 2 == 0).astype(float)
    a = rep.interval(week, series)
    assert a == rep.interval(week, series)
    assert a[0] < 0.36 and a[1] > 0.75   # whole weeks, unlike an IID request bootstrap
    assert rep.interval(week, series - series) == (0, 0)
    with pytest.raises(r.CheckFailed):
        rep.interval(week[:700], series[:700])
    with pytest.raises(r.CheckFailed):
        rep.interval(week[::4], series[::4])
    with pytest.raises(r.CheckFailed):
        rep.interval(week, series[:-1])


def test_partition_holds_back_membership_and_binary_differences_across_tables():
    n = 1000
    ledger = rep.Partition(n)
    i = np.arange(n)
    label = i % 2 == 0
    assert ledger.claim(i < 800, (i < 800) & label)
    assert ledger.claim(i < 400, (i < 400) & label)
    before = ledger.atom.copy()
    assert not ledger.claim((i >= 400) & (i < 795))   # subtraction of two earlier panels
    assert np.array_equal(before, ledger.atom)
    assert not ledger.claim((i >= 400) & (i < 785))   # a safe count but a small numerator and complement
    assert np.array_equal(before, ledger.atom)
    assert ledger.claim((i >= 400) & (i < 750))


def test_actual_denominators_and_selective_abstention_cost_are_computed_from_same_landmarks():
    observations = example()
    tables = rep.build_tables(observations)
    assert set(tables) == set(rep.TABLES) - {"provenance"}
    coverage = tables["coverage"].pivot(index="age", columns="stage", values="requests")
    for _, group in coverage.iterrows():
        assert group["still_open"] == group["weekly_sentence"] + group["unsupported_or_held"] + group["limited_history"] + group["unusually_long"]
        assert group["assigned"] > group["still_open"]
    long = tables["loss"].set_index("age").loc[r.LONG]
    mask = (observations.ages > 72) & (observations.rule == 9)
    y = observations.outcome[mask].astype(float)
    p = np.minimum(0.3, np.round(observations.raw[mask], 1))
    assert long["sentence_brier"] == pytest.approx(((p - y) ** 2).mean())
    assert long["sentence_optimism"] == pytest.approx((p - y).mean())
    assert long["sentence_minus_probability"] == pytest.approx(long["sentence_brier"] - long["probability_brier"])
    affected = tables["pause"].iloc[0]
    assert affected.paused == observations.paused.sum()
    assert affected.lost_coverage == pytest.approx(affected.paused / coverage.loc[r.LONG, "still_open"])
    assert affected.observed == pytest.approx(0.8)
    assert affected.random_withdrawal_expected_brier == pytest.approx(long.sentence_brier)
    assert affected.decision == "stop"    # over the coverage budget even though the rate misses the band
    assert tables["headlines"].agreement.eq(1).all()


def test_small_number_of_clipped_phrases_cannot_be_recovered_from_two_scores():
    obs = example()
    clipped = np.flatnonzero(obs.paused)
    restore = clipped[4:]
    obs.nearest[restore] = obs.wording[restore]
    obs.raw[restore] = 0.3
    obs.paused[restore] = False
    tables = rep.build_tables(obs)
    assert "pause" not in tables
    assert np.isnan(tables["loss"].set_index("age").loc[r.LONG, "uncapped_rounding_brier"])
    for name, frame in tables.items():
        rep.checked(name, frame)


@pytest.mark.parametrize("kept_per_age_week, verdict", [(10, "insufficient"), (20, "shadow check only")])
def test_pause_requires_enough_evidence_and_cannot_trigger_a_release(kept_per_age_week, verdict):
    obs = example()
    for age in (168, 336):
        for week in range(13):
            affected = np.flatnonzero((obs.weeks == week) & (obs.ages == age) & obs.paused)
            restore = affected[kept_per_age_week:]
            obs.raw[restore] = 0.30
            obs.nearest[restore] = 3
            obs.paused[restore] = False
    table = rep.checked("pause", rep.build_tables(obs)["pause"])
    assert table.iloc[0].decision == verdict
    if verdict == "insufficient":
        assert table[["observed_low", "observed_high"]].isna().all().all()
    else:
        assert table.iloc[0].lost_coverage <= 0.05 and table.iloc[0].observed_low >= 0.35


def test_seemingly_safe_phrase_with_a_tiny_complement_is_not_released():
    obs = example()
    mask = (obs.ages == 48) & (obs.wording == 1)
    obs.outcome[mask] = True
    obs.outcome[np.flatnonzero(mask)[:4]] = False
    out = rep.build_tables(obs)["sentences"]
    assert not ((out.age == "2 days") & (out.sentence == r.phrase(1))).any()


def test_missing_or_extra_unclassified_evidence_is_rejected_before_writing(tmp_path):
    output = tmp_path / "study"
    tables = rep.build_tables(example())
    tables["loss"]["surprise"] = 12
    with pytest.raises(r.CheckFailed):
        run.write_reports(tables, output, "2026-12-24T00:00:00Z", 20)
    assert not output.exists()
    with pytest.raises(r.CheckFailed):
        rep.checked("new_file", pd.DataFrame({"count": [999]}))


@pytest.mark.parametrize("field,bad", [("requests", 4), ("requests", -25), ("age", "new field"), ("observed", 0.99999),
                                       ("sentence", "some service"), ("observed_low", np.inf)])
def test_invalid_or_small_result_cannot_reach_a_report(field, bad):
    frame = rep.build_tables(example())["sentences"]
    frame.loc[0, field] = bad
    with pytest.raises(r.CheckFailed):
        rep.checked("sentences", frame)


def test_real_writer_accepts_only_preclassified_aggregates_and_never_replaces_them(tmp_path):
    folder = tmp_path / "open_landmarks"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run.write_reports(rep.build_tables(example()), folder, "2026-12-24T12:30:10Z", 17.2)
    assert {p.stem for p in folder.iterdir()} == set(rep.TABLES)
    for file in folder.glob("*.csv"):
        published = pd.read_csv(file)
        assert not rf.check(file.stem, published, rep.TABLES)
        assert all(not c.startswith("_") for c in published)
        assert not set(published.columns) & {"service", "neighborhood", "opened_at", "status", "ticket", "row", "time"}
    with pytest.raises(r.CheckFailed, match="existing output"):
        run.run(folder)


def test_an_unmatched_denominator_prevents_the_entire_write(tmp_path):
    tables = rep.build_tables(example())
    tables["loss"].loc[0, "requests"] += 50
    with pytest.raises(r.CheckFailed, match="denominator"):
        run.write_reports(tables, tmp_path / "study", "2026-12-24T00:00:00Z", 50)
    assert not (tmp_path / "study").exists()


def test_underpowered_statement_cannot_be_given_an_interval():
    statements = rep.build_tables(example())["sentences"]
    statements.loc[0, "weeks"] = 7
    with pytest.raises(r.CheckFailed, match="unsupported interval"):
        rep.checked("sentences", statements)


def test_bad_probabilities_or_screen_alignment_are_refused():
    obs = example()
    with pytest.raises(r.CheckFailed):
        rep.build_tables(replace(obs, raw=obs.raw[:-1]))
    with pytest.raises(r.CheckFailed):
        rep.build_tables(replace(obs, paused=np.zeros(len(obs.ages), dtype=bool)))
    with pytest.raises(r.CheckFailed):
        rep.build_tables(replace(obs, wording=np.zeros(len(obs.ages), dtype=int)))


def test_runner_exceptions_and_warnings_never_format_input_values(monkeypatch, capsys, tmp_path):
    def failure(*args):
        raise RuntimeError("invented sensitive detail")
    monkeypatch.setattr(run.data, "ROOT", tmp_path)
    monkeypatch.setattr(run, "run", failure)
    assert run.main(["--development"]) == 1
    assert "invented sensitive detail" not in capsys.readouterr().out
