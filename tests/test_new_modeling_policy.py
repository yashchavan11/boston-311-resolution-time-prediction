"""Choosing a method for each service from its past, on invented errors."""
import numpy as np
import pytest

from b311.models import TIME_SLOTS
from benchmarks.new_modeling import service_policy as sp


def test_a_service_changes_its_method_only_on_enough_evidence_and_a_clear_gain():
    clear, unclear = np.column_stack([np.full(400, 0.100), np.full(400, 0.095), np.full(400, 0.120)]), np.column_stack([np.full(400, 0.1000), np.full(400, 0.0995)])
    assert sp.best_so_far(clear) == 1 and sp.best_so_far(clear[:299]) == 0 and sp.best_so_far(unclear) == 0
    assert sp.best_so_far(np.empty((0, 3))) == 0


def test_the_mix_starts_from_all_services_and_moves_with_the_service():
    everyone = np.tile([0.10, 0.12], (1000, 1))                                              # the first method is better for everyone together
    nothing_yet = sp.mixing_weights(np.empty((0, 2)), everyone)
    assert nothing_yet.sum() == pytest.approx(1.0) and nothing_yet[0] > 0.99
    own = np.tile([0.12, 0.10], (3000, 1))                                                   # and the second one is better for this service
    assert sp.mixing_weights(own, everyone)[1] > 0.99
    even = sp.mixing_weights(np.tile([0.10, 0.10], (50, 1)), np.tile([0.10, 0.10], (50, 1)))
    assert even.tolist() == pytest.approx([0.5, 0.5])


def test_every_service_has_one_kind():
    listed = [name for names in sp.KINDS.values() for name in names]
    assert len(listed) == len(set(listed)) and sp.kind_of("Illegal Parking") == "enforcement" and sp.kind_of("Other") == sp.ANYTHING_ELSE


def test_a_cell_of_the_week_starts_from_the_slot_it_lies_in():
    slot = lambda weekday, name: TIME_SLOTS[sp._slot_of(weekday, [p[2] for p in sp.PARTS_OF_DAY].index(name))]
    assert slot(1, "morning") == "working_hours" and slot(1, "evening") == "weekday_off_hours" and slot(1, "night") == "weekday_off_hours"
    assert slot(4, "late afternoon") == "working_hours" and slot(4, "evening") == "weekend_or_holiday" and slot(6, "morning") == "weekend_or_holiday"


def test_what_counts_as_success_is_in_the_header():
    text = " ".join(sp.__doc__.split())
    for words in ("was committed before the first run", "at least 2% lower error than the released model", "judges the whole procedure of choosing", "Not a procedure anyone could follow",
                  "Illegal Graffiti stays with counts only whatever comes out here"):
        assert words in text
