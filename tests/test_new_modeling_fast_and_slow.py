"""Quick and long requests: what became of a request, what goes with it beyond chance, and a forecast in two parts. Invented requests."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from b311.target import CLOSED, COMPETING, STILL_OPEN
from benchmarks.new_modeling import fast_and_slow as fs
from benchmarks.new_modeling.recoverable import safe_split

ROOT = Path(__file__).resolve().parents[1]


def test_what_became_of_a_request():
    time_days = np.array([0.02, 0.5, 1.0, 3.0, 30.0, 45.0, 2.0, 50.0])
    state = np.array([CLOSED] * 6 + [COMPETING, STILL_OPEN])
    assert fs.ways(time_days, state).tolist() == ["closed within an hour", "closed in an hour to a day", "closed in an hour to a day", "closed in 1 to 7 days", "closed in 7 to 30 days",
                                                  "closed after more than 30 days", "handed to another queue", "still open"]


def test_a_split_hides_enough_parts_that_no_small_one_can_be_worked_out():
    out = safe_split({"a": 500, "b": 480, "c": 20, "d": 4}, 1004)
    assert np.isnan(out["d"]) and np.isnan(out["c"]) and out["a"] == 500 / 1004 and out["_a"] == 500          # c goes with d: together they are 24
    out = safe_split({"a": 500, "b": 3, "c": 4}, 507)
    assert np.isnan(out["a"]) and np.isnan(out["b"]) and np.isnan(out["c"])                                  # two small ones hold only seven: a third has to go too
    out = safe_split({"a": 500, "b": 6, "c": 9, "d": 0}, 515)
    assert out["a"] == 500 / 515 and np.isnan(out["b"]) and np.isnan(out["c"]) and out["d"] == 0.0             # two that hold fifteen, and nobody is safe to say
    out = safe_split({"a": 500, "b": 60}, 560)
    assert not np.isnan(out["a"]) and not np.isnan(out["b"])
    with pytest.raises(ValueError):
        safe_split({"a": 5}, 6)


def test_a_group_that_means_nothing_explains_nothing_and_one_that_decides_explains_everything():
    rng = np.random.default_rng(1)
    service = np.repeat(["a", "b"], 3000)
    decides = rng.integers(0, 2, 6000)
    y = decides.astype(float)
    assert fs.beyond_chance(y, service, decides, rng) == pytest.approx(1.0, abs=0.01)
    assert abs(fs.beyond_chance(y, service, rng.integers(0, 200, 6000), rng)) < 0.02                         # two hundred groups explain 7% of anything by chance: taken off
    # What only tells the services apart explains nothing inside a service.
    apart = (service == "a").astype(float) * 0.5 + (rng.random(6000) < 0.3)
    assert abs(fs.beyond_chance(apart, service, service, rng)) < 1e-9


def test_a_forecast_in_two_parts_never_falls_and_never_passes_its_level():
    out = fs.put_together(np.array([0.8, 0.4]), np.array([[0.5, 0.4, 0.9, 1.0, 1.0], [0.1, 0.2, 0.3, 1.2, 1.0]]))
    assert out[0].tolist() == pytest.approx([0.4, 0.4, 0.72, 0.8, 0.8]) and out[1].tolist() == pytest.approx([0.04, 0.08, 0.12, 0.4, 0.4])
    curve = np.array([[0.2, 0.4, 0.5, 0.6, 0.8]])
    assert np.allclose(fs.put_together(curve[:, -1], fs.shape_of(curve)), curve)                             # taken apart and put together again, a curve is itself


def test_a_model_that_learns_nothing_gives_back_the_counted_chance():
    rng = np.random.default_rng(0)
    design = pd.DataFrame({"noise": rng.random(4000)})
    start = np.full(4000, 0.3)
    y = (rng.random(4000) < 0.3).astype(float)
    guess = fs.boosted(design, y, start, np.arange(3000), np.arange(3000, 4000), [])
    assert abs(guess.mean() - 0.3) < 0.03 and guess.std() < 0.06


def test_what_counts_as_an_improvement_is_in_the_header():
    text = " ".join(fs.__doc__.split())
    for words in ("was committed before the first run", "at least 2% better than the released model", "with an interval that excludes zero", "No setting is tuned", "a generous upper limit, and not a forecast"):
        assert words in text
    source = (ROOT / "benchmarks" / "new_modeling" / "fast_and_slow.py").read_text(encoding="utf-8")
    assert "groups.problems()" in source and "raise SmallGroupFound" in source
