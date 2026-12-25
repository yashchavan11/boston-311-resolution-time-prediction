"""A small eight-window rehearsal with generated cases and actual tree fitting."""
import numpy as np
import pandas as pd

from b311.asof import as_of
from b311.closure import NOT_CLOSED, RESOLVED, TRANSFERRED
from b311.target import outcome_frame
from benchmarks.new_modeling import area_mixture as m, area_mixture_study as study
from tests.test_time_exposure import invented


def fixture():
    entries = []
    for d, date in enumerate(pd.date_range("2026-06-01", "2026-11-22")):
        for index in range(17):
            start = date + pd.Timedelta(hours=(index*7 + 2) % 24, minutes=(d*13+index*11) % 60)
            city = ("east", "west", None)[(index+d) % 3]
            service = "A" if index < 16 else "B"   # one less common service remains below full support
            duration = (1., 10., 36., 82., None, 2., 43., 160.)[(index+d) % 8]
            state = TRANSFERRED if duration == 2 else RESOLVED
            # The source clock assigns the first occurrence of the
            # repeated hour. Make this positive fixture unambiguous.
            if duration is not None and date.month in (10, 11):
                opened = start.tz_localize("America/New_York", ambiguous=True)
                end = opened + pd.Timedelta(hours=duration)
                if end.month == 11 and end.day == 1 and end.hour == 1:
                    duration += 2
            if duration is None or start + pd.Timedelta(hours=duration+2) >= study.data.END:
                duration, state = None, NOT_CLOSED
            entries.append((start, duration, state, service, city))
    return invented(entries)


def test_eight_folds_share_one_tree_fit_per_fold_and_only_use_the_prior_publication(monkeypatch):
    cases = fixture()
    checks = []
    fit = m.train.fit
    # Replace any real file lookup with an invented earlier system.
    monkeypatch.setattr(m.train, "load_legacy", lambda _end: cases)
    def earlier(cases, current, until):
        old = as_of(cases, until).reset_index(drop=True)
        assert old.opened_at.lt(until).all() and old.closed_at.dropna().lt(until).all()
        x = m.train.observed_features(old, m.train.state(old, until))
        return x, outcome_frame(old, until)
    monkeypatch.setattr(m.train, "legacy_inputs", earlier)
    def small(cases, old, x, until):
        checks.append(until)
        return fit(cases, old, x, until, threads=1, rounds=3)
    monkeypatch.setattr(m.train, "fit", small)
    query = m.m5.five_minutes(cases)
    m.pilot(cases, query, study.prepare(cases, pilot=True))
    view = study.prepare(cases)
    masks = study.stats.populations(view)
    baselines = m.counts(cases, query, view)
    estimates, elapsed = m.refit(cases, query, view, baselines)
    assert checks == [m.train.training_cutoff(fold.train_cutoff) for fold in study.stats.FOLDS]
    assert elapsed > 0 and set(estimates) == {m.DEFAULT, m.POOL, m.MIX, m.LAG}
    assert all(np.isfinite(values).all() for values in estimates.values())
    assert all((np.diff(values, axis=1) >= -1e-12).all() for values in estimates.values())
    assert masks["primary","initial_support"].any()
    assert (masks["primary","all"] & ~view.supported).any()
    tables = study.evaluate(view, masks, {**baselines, **estimates})
    monkeypatch.setattr(study, "COUNTS", {k: int(v.sum()) for k,v in masks.items() if k[0] != "30d"})
    tables["provenance"] = study.provenance("b"*40, "2026-12-24T23:00:00Z", elapsed+1, elapsed)
    study.validate(tables)
    # Verify the control checker independently of a stored Boston result.
    convert = lambda f: f.replace({"method": {m.DEFAULT: study.past.CONTROL}})
    reference = {"scores": convert(tables["scores"]).set_index(["question", "population", "method"]),
                 "calibration": convert(tables["calibration"]).set_index(["question", "population", "method", "hours"]),
                 "decision": tables["decision"].set_index("question")}
    study.verify(view, masks, baselines, reference)
    study.verify(view, masks, {**baselines, **estimates}, reference, refitted=True)
