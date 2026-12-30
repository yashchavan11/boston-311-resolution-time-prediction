"""Generated observations only. Confirm the grid's changing clock and denominator."""
from types import SimpleNamespace

from benchmarks.service import reported_grid
from deploy.resident import protocol, worker


def test_cannot_count_a_daily_response_as_a_weekly_forecast(monkeypatch):
    class Optional:
        def predict(self, obs, age, *, use_words, area):
            assert not use_words and area is None
            if age >= 86400:
                return None
            return {"probabilities": (.28, .42, .96 if age < 3600 else .53),
                    "used_text": False, "used_area": False, "first_day": age < 3600}

    model = SimpleNamespace(ref=SimpleNamespace(roster=protocol.SERVICES), optional=Optional(),
                            resident_rules=bytes([worker.DAY] * len(protocol.SERVICES)))
    subset = tuple(reported_grid.clocks())[:5]
    monkeypatch.setattr(reported_grid, "clocks", lambda: iter(subset))
    result = reported_grid.measure(model)
    assert result["source"] == "invented" and result["per_age"] == 5
    assert result["observed"][120]["one_day"] == 5
    assert result["observed"][300]["week"] == 0
    assert result["observed"][3600]["week"] == 5
    assert result["observed"][86400]["withheld"] == 5
    assert result["observed"][86400]["services_with_an_answer"] == 0
