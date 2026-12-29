"""Generated checks for the answer-availability diagnostic."""
from datetime import datetime
from types import SimpleNamespace

import pytest

from benchmarks.service import display_audit as audit
from deploy.resident import protocol


class Model:
    def __init__(self):
        self.ref = SimpleNamespace(roster={"Pothole"}, forecast=lambda *_: [[.6, .91, .97]])

    def forecast(self, observation, mode, *, allow_words):
        assert not allow_words and not observation.words
        return {"reason": "ready", "method": "incumbent", "used_text": False,
                "week": .97 if mode == "intake" else .38}


def test_balanced_service_clock_grid():
    grid = list(audit.clocks())
    assert len(grid) == len(set(grid)) == 840
    assert len(audit.AGES) == 11
    assert all(sum(name == service for name, _ in grid) == 28 for service in protocol.SERVICES)


def test_no_alternative_if_reference_curve_is_different():
    now = datetime(2027,4,12,8,5,tzinfo=audit.BOSTON)
    model = Model()
    assert audit.classify(model,"Pothole",now,1800) == ("upper", (1,3))
    assert audit.classify(model,"Pothole",now,14400) == ("shown", ())
    assert audit.classify(model,"Pothole",now,604800) == ("upper", ())
    model.ref.forecast = lambda *_: [[.6,.8,.99]]
    with pytest.raises(protocol.Invalid):
        audit.classify(model,"Pothole",now,1800)


def test_aggregate_output_has_no_requests_or_raw_probabilities(monkeypatch):
    def decision(model, service, opening, age):
        if age == 1800:
            return "upper", (1,)
        return "support", ()
    monkeypatch.setattr(audit,"classify",decision)
    totals = audit.summarize(object())
    assert totals["shorter"] == {"one":840,"three":0,"either":840}
    assert totals["by_age"][1800] == {"upper":840}
    assert totals["by_age"][86400] == {"support":840}
