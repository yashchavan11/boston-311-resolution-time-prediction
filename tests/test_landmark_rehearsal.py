"""No real file or protocol is needed for the L1 negative controls."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from benchmarks.new_modeling import landmark_rehearsal as l1
from benchmarks.new_modeling import lifecycle as lc


END = l1.START
D = lc.DAY
H = pd.Timedelta(hours=1)


def snapshot(delta, lag=3, **teams):
    cutoff = END + delta
    frame = pd.DataFrame({"team": pd.Series(teams)})
    frame.index.name = "case_id"
    return lc.Copy(cutoff+H, frame, retrieved_at=cutoff+lag*H, data_through=cutoff)


def value(items, at=END+3*H):
    return l1.movement(items, at).at["a"]


def test_exact_open_boundary_and_ambiguous_crossing():
    assert value([snapshot(-7*D, a="A"), snapshot(-D, a="B"), snapshot(0*D, a="B")]) == l1.CHANGED
    assert value([snapshot(-8*D, a="A"), snapshot(-6*D, a="B"), snapshot(0*D, a="B")]) == l1.UNKNOWN
    assert value([snapshot(-7*D, a="A"), snapshot(0*D, a="B")]) == l1.UNKNOWN
    assert value([snapshot(-7*D, a="A"), snapshot(0*D, a="A")]) == l1.UNKNOWN
    assert value([snapshot(-6*D, a="A"), snapshot(0*D, a="A")]) == l1.UNKNOWN


def test_presence_blank_and_between_copy_reversal():
    start = snapshot(-7*D, a="A")
    end = snapshot(0*D, a="A")
    assert value([start, snapshot(-4*D, b="B"), end]) == l1.UNKNOWN
    assert value([start, snapshot(-4*D, a=""), end]) == l1.UNKNOWN
    assert value([start, snapshot(-4*D, a="A"), end]) == l1.UNCHANGED
    assert value([start, snapshot(-4*D, a="B"), end]) == l1.CHANGED
    assert value([start, snapshot(-4*D, a="B"), snapshot(-2*D, a=""), snapshot(0*D, a="B")]) == l1.CHANGED
    assert value([start, snapshot(-4*D, a="B"), snapshot(0*D, b="A")]) == l1.ABSENT


def test_receipt_not_publication_and_later_data_is_irrelevant():
    prior = [snapshot(-9*D, a="A"), snapshot(-5*D, a="A"), snapshot(-D, a="A")]
    later = snapshot(0*D, lag=8, a="B")
    assert value(prior+[later]) == value(prior) == l1.UNCHANGED
    assert value(prior+[later], END+8*H) == l1.CHANGED
    later.cases.loc["a", "team"] = "future only"
    assert value(prior+[later]) == value(prior)


def test_a_target_change_is_not_a_team_change():
    items = [snapshot(x*D, a="A") for x in (-8, -4, 0)]
    for i, copy in enumerate(items):
        copy.cases["target"] = str(i)
    assert value(items) == l1.UNCHANGED


@pytest.mark.parametrize("close,transfer,expected", [(1.,np.inf,1.), (168.,np.inf,1.), (np.nextafter(168.,169.),np.inf,0.),
                                                    (np.inf,np.inf,0.), (64.,12.,0.), (np.inf,48.,0.)])
def test_qualifying_exit_after_the_confirmed_status(close, transfer, expected):
    assert l1.labels([close],[transfer],[False])[0] == expected
    assert np.isnan(l1.labels([close],[transfer],[True])[0])


@pytest.mark.parametrize("close,transfer", [(0.,np.inf),(-1.,np.inf),(6.,6.),(np.inf,0.),(None,np.inf)])
def test_prior_or_ambiguous_exit_cannot_be_scored(close, transfer):
    with pytest.raises(ValueError):
        l1.labels([close],[transfer],[False])


def group(week):
    status = l1.START + pd.DateOffset(weeks=week)
    keys = pd.Index([f"invented-{week}-{i}" for i in range(128)])
    moves = np.tile([l1.CHANGED, l1.UNCHANGED, l1.UNKNOWN, l1.UNCHANGED], 32)
    context = np.full(len(keys), week % 2)
    c = l1.Cohort(week, status, status+3*H, keys, context, moves, moves)
    return c, l1.Followup(keys, (moves==l1.CHANGED).astype(float),
                           np.full(len(keys), (status+l1.WEEK+6*H).value, dtype="int64"))


def test_labels_received_at_or_after_the_forecast_are_unavailable():
    a, first = group(0)
    b, second = group(2)
    query, _ = group(4)
    delayed = replace(second, available_ns=np.full(len(b.keys), query.received.value, dtype="int64"))
    base, new = l1.forecast([(a,first)], query)
    for labels in (np.zeros(len(b.keys)), np.ones(len(b.keys)), np.full(len(b.keys), 4.)):
        same = l1.forecast([(a,first),(b,replace(delayed,yt=labels))],query)
        np.testing.assert_array_equal(same, [base,new])
    assert np.array_equal(base[query.movement==l1.UNKNOWN], new[query.movement==l1.UNKNOWN])
    assert (new[query.movement==l1.CHANGED] > base[query.movement==l1.CHANGED]).all()
    with pytest.raises(ValueError):
        l1.forecast([(a, replace(first,available_ns=np.full(len(a.keys),(a.status+7*D).value)))],query)


@pytest.mark.parametrize("bad", ["week","key","alignment","value","prior","duplicate"])
def test_opportunities_cannot_be_repeated_dropped_or_changed(bad):
    a, y = group(0)
    b, _ = group(2)
    prior = [(a,y)]
    if bad == "week":
        b = replace(b, week=0)
    if bad == "key":
        b = replace(b, keys=a.keys)
    if bad == "alignment":
        prior = [(a,replace(y,keys=y.keys[::-1]))]
    if bad == "value":
        prior = [(a,replace(y,yt=y.yt+2))]
    if bad == "prior":
        prior = []
    if bad == "duplicate":
        prior = prior+prior
    with pytest.raises(ValueError):
        l1.forecast(prior,b)


def test_movement_shuffle_preserves_each_group_and_the_unknowns():
    states = np.tile([-1,0,1,1,1,0,0], 500)
    membership = np.arange(len(states))%4
    permuted = l1.shuffle_movement(states,membership,np.random.default_rng(1))
    assert np.array_equal(states<0, permuted<0) and not np.array_equal(states,permuted)
    for key in range(4):
        np.testing.assert_array_equal(np.sort(states[membership==key]), np.sort(permuted[membership==key]))


@pytest.mark.parametrize("fraction", [0.,.02,.05])
def test_unknown_outcome_has_the_sharp_upper_margin_on_the_matched_pair(fraction):
    rng = np.random.default_rng(400)
    x, y = rng.random((2, 40))
    truth = np.full(len(x), np.nan)
    expected = [max((a-t)**2 - (1-fraction)*(b-t)**2 for t in (0,1)) for a,b in zip(x,y)]
    np.testing.assert_allclose(l1.upper(x, y, truth, fraction), expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(l1.upper(x, x, truth, 0.), np.zeros(len(x)))


def test_analytical_oracle_gain_is_distinct_from_a_two_rate_power_test():
    def relative(p, q):
        mean = .8*p + .2*q
        return .8*.2*(p-q)**2 / (mean*(1-mean))
    assert relative(.16,.36) == pytest.approx(.04)
    assert relative(.16,.21) < .003 and relative(.16,.16) == 0.


def test_no_external_path_or_provider_is_accepted(capsys, monkeypatch):
    monkeypatch.setattr(l1, "run", lambda: pytest.fail("unexpected input"))
    assert l1.main(["--input", "private"]) == 2
    assert "private" not in capsys.readouterr().out


def test_smoke_failure_prints_no_unverified_content(capsys, monkeypatch):
    def boom():
        raise ValueError("private problem")
    monkeypatch.setattr(l1, "run", boom)
    assert l1.main([]) == 1
    out = capsys.readouterr()
    assert "private" not in out.out and "locked" in out.out and not out.err


def test_calendar_resampling_can_veto_a_gain_driven_by_a_single_large_week():
    # Every time block has outcomes on both sides. The first week is
    # favorable and enormous. The others are ties. Excluding the first
    # week must yield a zero upper difference and stop the comparison.
    rng = np.random.default_rng(42)
    draws = {w: rng.integers(0, l1.TEST//w, size=(l1.DRAWS, l1.TEST//w)) for w in (1,2)}
    def panel(n, improved):
        truth = np.tile([0., 1.], n)
        base = np.full(len(truth), .5)
        return (truth if improved else base), base, truth
    assert l1.passes([panel(40,True)]*8, .02, draws)
    assert not l1.passes([panel(400,True)] + [panel(40,False)]*7, .02, draws)
    assert not l1.passes([panel(10,True)]*8, .02, draws)


def test_averaging_separate_block_ratios_would_get_this_wrong():
    # Small groups improve, while large groups lose. Weight by actual
    # filings even when a resample includes a block more than once.
    truth = np.tile([0.,1.], 40)
    tiny = truth, np.full(len(truth), .5), truth
    longer = np.tile(truth, 60)
    large = np.full(len(longer), .7), np.full(len(longer), .5), longer
    draws = {w: np.tile(np.arange(l1.TEST//w), (l1.DRAWS,1)) for w in (1,2)}
    assert not l1.passes([tiny, large]*4, .02, draws)


@pytest.mark.parametrize("scenario", ["null", "weak", "strong"])
def test_the_simulated_assignment_and_exit_probabilities_are_distinct_controls(scenario):
    for s in range(2):
        for a in range(2):
            for w in range(2):
                p, ordinary, moved = l1.scenarios(scenario, s, a, w)
                assert 0 < p < 1 and 0 < ordinary <= moved < 1
                assert moved-ordinary == pytest.approx({"null":0., "weak":.05, "strong":.2}[scenario])


def test_identical_omission_in_both_tables_fails_before_fitting(monkeypatch):
    groups = [group(n) for n in range(l1.TRAIN+l1.TEST)]
    monkeypatch.setattr(l1, "N", 128)
    original, followup = groups[-1]
    keys = original.keys[:-1]
    groups[-1] = (
        replace(original, keys=keys, group=original.group[:-1], movement=original.movement[:-1], shuffled=original.shuffled[:-1]),
        replace(followup, keys=keys, yt=followup.yt[:-1], available_ns=followup.available_ns[:-1]))
    monkeypatch.setattr(l1, "forecast", lambda *_args, **_kwargs: pytest.fail("Population check too late"))
    with pytest.raises(ValueError):
        l1.compare(groups, shuffled=False)
