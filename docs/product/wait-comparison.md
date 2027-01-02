# What the guide can say after a long wait

A report has been open for a week. Can we help if the model withholds its numerical estimate? Two different groups of earlier filings can support a historical comparison. Neither group establishes when this particular report will close.

Run the [generated example](../../benchmarks/service/wait_comparison.py) from the project root in the development environment.

```sh
python -I -B benchmarks/service/wait_comparison.py
python -B -m pytest -q -p no:cacheprovider tests/test_wait_comparison.py
```

## Why a number might be missing

The [conditional model](../../b311/resident_lab/conditional.py) requires more than 20% estimated survival in the original queue, at least 100 modeled survivors and a separate support check. Even a supported answer can fall outside the [display range](../../b311/resident_lab/deadlines.py). At seven days, an invented 35% chance of a qualifying closure over the next week rounds to four tenths. The ceiling is three, so the number is withheld. The guide never lowers the probability to make it fit. Only a verified limited reply for an eligible report can lead to a historical comparison. A timeout or uncertain status cannot.

## Two questions and two denominators

Let the wait be at least *d* but less than *d + 1* elapsed days. All examples use one invented service. The table shows two pairs of invented samples at day seven. All the other checks pass in each pair.

| Question | Count | Relevant 95% Wilson bound | Historical statement allowed |
|---|---:|---:|---|
| Still open a week later among those already waiting | 70 of 100 | Lower 60.42% | Yes |
| Same question, one fewer still open | 69 of 100 | Lower 59.37% | No |
| Still open at the start of this wait among all filings | 12 of 100 | Upper 19.81% | Yes |
| Same question, one more still open | 13 of 100 | Upper 20.98% | No |

**Similar waits.** Use only filings whose age at the cutoff is strictly greater than *d + 8* days. Divide those still open past *d + 8* by everyone still open past *d*. This deliberately conservative fraction cannot exceed the observed survivor fraction for any age in the band plus a week. The lower bound must exceed 60%. At least 100 must be open past *d + 1*, including at least 11 open past *d + 8* and 11 who exit by *d + 7*. At least four opening weeks must each contribute 11 past *d + 1*. Removing any opening week must leave a fraction above 55%.

**Longer than usual.** Start from all filings old enough to pass *d + 1* strictly before the cutoff. The upper bound for the share still open past *d* must be below 20%. Require 100 filings, 11 exits by *d*, 11 open past *d + 1* and six opening weeks of at least 11 filings. Removing any opening week must leave the share below 25%. Repeat the three count checks on filings that passed *d + 1* in the preceding 56 days, including the window's start. Their share still open past *d* must also be below 25%.

An exit includes a recorded transfer or duplicate. Such an exit stops the original wait but does not count as a qualifying closure for the personal forecast. A recorded closure cannot establish that a repair happened.

## Which result appears?

A valid numerical forecast has priority. Otherwise, consider similar waits first and longer-than-usual waits second. Both can be true if most cases exited early and the remaining group moves slowly. If neither passes, offer follow-up guidance. The [tests](../../tests/test_wait_comparison.py) include this overlap and exact timing boundaries.

The examples assume a complete service history and wait 42 elapsed days from Boston midnight following the twentieth opening. Opening weeks start on Monday in Boston. Waits use elapsed time, including across a clock change. A comparison applies only from day seven up to day 30, and expires at the next whole day or after 90 seconds, whichever comes first.

The bounds use the central 95% Wilson formula with *z* = 1.95996398454. They screen a descriptive comparison. Shared storms or staffing changes can link outcomes within weeks. The checks do not establish 95% accuracy, future performance or how often real visitors get answers. The example does not load a fitted model, reproduce the historical fitting data or modify the serving policy.
