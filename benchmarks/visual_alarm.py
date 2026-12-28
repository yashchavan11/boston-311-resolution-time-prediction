"""Exact population counterexample for input-only drift alarms on the generated pictures.

An analytical follow-up to the simulation, without fitted or real parameters.
Run with python -I -B benchmarks/visual_alarm.py. All arithmetic for the shift
and its losses is rational. Alarm probabilities use finite binomial sums.
"""
from fractions import Fraction as F
from functools import lru_cache
import math

QUALIFY = F(65, 100) * F(9, 10) * F(88, 100)
SEVERE = F(41, 65)  # Conditional on an image qualifying.
MATCH = F(89, 100)
BIT = SEVERE * MATCH + (1 - SEVERE) * (1 - MATCH)
WEEKS = 8
WEEKLY_CASES = 448
# The Brier comparison is averaged across all three horizons. In this
# generator each has the same difference in means conditional on severity.
EFFECT = F(-34, 100)


def require(ok):
    if not ok:
        raise ValueError("Counterexample failed")


def posterior(sensitivity, false_positive):
    """Return bit frequency and severe shares at bit=0 and bit=1."""
    require(0 <= sensitivity <= 1 and 0 <= false_positive <= 1)
    r = SEVERE * sensitivity + (1 - SEVERE) * false_positive
    require(0 < r < 1)
    return r, (SEVERE * (1 - sensitivity) / (1 - r), SEVERE * sensitivity / r)


def worlds():
    rate, stable = posterior(MATCH, 1 - MATCH)
    hidden_sensitivity = (rate - (1 - SEVERE) * MATCH) / SEVERE
    hidden, inverted = posterior(hidden_sensitivity, MATCH)
    require(rate == BIT == hidden and all(
        y - SEVERE == -F(24, 41) * (x - SEVERE) for x, y in zip(stable, inverted)))
    return {
        "stable": (rate, stable),
        "visible reversal": posterior(1 - MATCH, MATCH),
        "hidden reversal": (hidden, inverted),
        # Shift how often each class of tile arrives, keeping the distribution
        # of outcomes given each observed combination exactly the same.
        "benign shift": (1 - rate, stable),
    }


def excess(world, weight=F(1)):
    """Expected Brier difference from the frozen text + availability oracle."""
    require(0 <= weight <= 1)
    stable = worlds()["stable"][1]
    rate, current = worlds()[world]
    total = F(0)
    for freq, prior, actual in zip((1 - rate, rate), stable, current):
        movement = weight * EFFECT * (prior - SEVERE)
        difference = EFFECT * (actual - SEVERE)
        total += freq * (movement**2 - 2 * movement * difference)
    return QUALIFY * total


def mass(n, k, p):
    return math.comb(n, k) * p**k * (1 - p)**(n-k)


@lru_cache(maxsize=2)
def weekly_alarm(rate):
    """End-of-week alert on a >10 point difference from the true training rate."""
    p = float(rate)
    freq = float(QUALIFY)
    # 0.502 and 0.702 are exact boundaries. Never round a tie into an alarm.
    require(BIT == F(602, 1000))
    probability = math.fsum(
        mass(WEEKLY_CASES, n, freq) * math.fsum(
            mass(n, k, p) for k in range(n + 1) if abs(1000*k - 602*n) > 100*n
        )
        for n in range(100, WEEKLY_CASES + 1)
    )
    require(0 <= probability <= 1)
    return probability


def score(world):
    # Forecast this week before looking at this week's inputs. A latch
    # triggered after the last forecast has no effect on these eight weeks.
    alarm = weekly_alarm(worlds()[world][0])
    exposed = math.fsum((1 - alarm)**i for i in range(WEEKS))
    change = float(excess(world))
    return alarm, 1 - (1 - alarm)**(WEEKS - 1), exposed, change, change * exposed / WEEKS


def main():
    print("Analytical toy population only. Negative Brier differences favor the visual correction.")
    print("World              weekly alarm  any useful-time alarm  active weeks   always on    guarded")
    for name in worlds():
        one, any_early, exposed, change, guarded = score(name)
        print(f"{name:19} {one:10.4%} {any_early:21.4%} {exposed:12.4f} {change:+11.6f} {guarded:+10.6f}")
    require(excess("hidden reversal") == -F(89, 41) * excess("stable") > 0)
    require(score("hidden reversal")[:3] == score("stable")[:3])
    require(score("benign shift")[:3] == score("visible reversal")[:3])


if __name__ == "__main__":
    main()
