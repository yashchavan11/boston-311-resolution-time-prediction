"""The City's target as part of a forecast: which target a service has on a morning, its record, and the target believed. Invented cases."""
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.new_modeling import target_forecasts as tf
from benchmarks.new_modeling.target_forecasts import EDGES, at_its_word, current_group, recent_record
from benchmarks.next_model.tracking import DAY_NS

ROOT = Path(__file__).resolve().parents[1]
ns = lambda days: (np.asarray(days, dtype="float64") * DAY_NS).round().astype("int64")


def test_the_current_target_is_the_most_common_one_of_the_last_weeks():
    #            service 0: target A long ago (many), target B lately (few); service 1: only old cases; service 2: no target at all
    opened = np.r_[np.arange(50), [95.0, 96.0, 97.0], [10.0, 11.0], [98.0]]
    service = np.r_[np.zeros(53), np.ones(2), [2]].astype(int)
    group = np.r_[np.zeros(50), np.ones(3), np.zeros(2), [-1]].astype(int)
    found = current_group(group, service, ns(opened), ns([40.0, 96.5, 100.0]), n_services=4, n_groups=2, days=28)
    assert found[:, 0].tolist() == [0, 1, 1]                             # three recent cases outvote fifty old ones: that is how a change of policy is noticed
    assert found[:, 1].tolist() == [0, 0, 0]                             # nothing lately: the old one stands
    assert found[:, 2].tolist() == [-1, -1, -1] and found[:, 3].tolist() == [-1, -1, -1]


def test_a_case_filed_that_morning_does_not_vote():
    found = current_group(np.array([0]), np.array([0]), ns([5.0]), ns([5.0, 5.001]), 1, 1, 28)
    assert found[:, 0].tolist() == [-1, 0]


def test_a_record_counts_only_what_was_known_that_morning():
    opened, closed = ns([0.0, 1.0, 2.0, 9.5]), np.array([True, False, True, True])
    n, k = recent_record(opened, closed, 3.0, ns([2.9, 3.0, 5.0, 12.0, 12.5]), 56.0)
    assert n.tolist() == [0, 1, 3, 3, 4] and k.tolist() == [0, 1, 2, 2, 3]   # the case of day 9.5 can be judged from day 12.5 on, though it closed earlier
    n, _ = recent_record(opened, closed, 3.0, ns([60.0]), 56.0)
    assert n.tolist() == [2]                                              # filed more than 59 days before the morning: no longer part of the record


def test_the_target_at_its_word():
    steps = at_its_word(np.array([1.0, 3.0, np.nan]))
    assert steps[0].tolist() == [0.0 if e < 1.0 else 1.0 for e in EDGES] and steps[1][EDGES.index(3.0)] == 1.0 and steps[1][EDGES.index(2.0)] == 0.0
    assert not steps[2].any()                                             # no target promises nothing


def test_what_counts_as_success_is_in_the_header():
    text = " ".join(tf.__doc__.split())
    for words in ("written down and committed before the first run", "a lower squared error than the service's record", "at least 2% better than the released model",
                  "recovers more of what full history would give than the scaled start does during the first two weeks", "No request's own target is used"):
        assert words in text


def test_the_study_takes_part_in_the_comparison_across_tables():
    from benchmarks.new_modeling import fields
    source = (ROOT / "benchmarks" / "new_modeling" / "target_forecasts.py").read_text(encoding="utf-8")
    assert "groups.problems()" in source and "raise SmallGroupFound" in source
    for key, table in fields.REGISTRY.items():
        folder, name = key.rsplit("/", 1)
        if folder == "target_forecasts":
            has_count = any(f.kind == "count" and not column.startswith("_") for column, f in table.fields.items())
            assert (f'folder, "{name[:-4]}", groups' in source) == has_count, name
