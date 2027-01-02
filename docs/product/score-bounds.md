# Could missing information change the winner?

A score can be precise on one set of reports and much less informative for the entire city. The [missing-evidence example](../../benchmarks/score_bounds.py) measures how much the comparison can change under two different information gaps.

```sh
python -I -B benchmarks/score_bounds.py
python -B -m pytest -q -p no:cacheprovider tests/test_score_bounds.py
```

The example uses two invented reports. Both methods forecast a qualifying closure by each of three deadlines. Their paired score is the candidate's average squared error minus the baseline's. A negative difference favors the candidate. The same report, origin, clock and deadline order must be used on both sides. Matching those inputs is the caller's responsibility.

## When we have forecasts but incomplete labels

Suppose we know that a report remained open past day one. Its later outcome has not matured. The three cumulative labels could be `000`, `001` or `011`. The sequence `010` is impossible because the recorded closure does not disappear. A competing exit in the original episode gives zeros for all deadlines.

For each report, the function considers every possible position of the first qualifying event consistent with the known labels. It uses cumulative sums to calculate the paired differences and keeps the smallest and largest. The mean of these limits is attainable when each row is a different report and there are no additional constraints across rows. Repeated observations on the same report require joint constraints. Separately bounding them can give overly wide results.

| Generated example | Lowest difference | Highest difference |
| --- | ---: | ---: |
| Some deadlines unknown | −0.0583 | +0.0083 |
| All outcomes observed, with the second report closing by the last deadline | −0.0583 | −0.0583 |
| The same complete sample, plus an entirely missing 10% of the intended population | −0.1525 | +0.0475 |

## When reports are absent altogether

For an absent fraction `m` of the entire target population, combine the observed and absent groups using `(1 − m) × observed difference + m × missing difference`. If nothing is known about the missing group, its paired loss difference can range from −1 to +1. The final row uses this worst case. Tighter limits need evidence about that group. The 10% here is an invented stress test.

These are sensitivity bounds. They account for missing information and leave ordinary sampling uncertainty unresolved. A valid result still requires the [completed observation checks](evaluation_boundaries.md), forward validation, paired time blocks and a comparison of who receives an answer. The script neither fills in outcomes nor changes the evaluation protocol.
