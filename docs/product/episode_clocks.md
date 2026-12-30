# Which clock should follow a reopening or transfer?

**Every case, link, clock and score here is synthetic.** The [experiment](../../benchmarks/episode_clocks.py) tests an evaluation design. It uses no Boston records, makes no network requests and saves no predictions.

Suppose an original request spent two weeks in one queue and a successor opened yesterday. A resident checking now wants to know the chance that the active record will reach a qualifying closure in the next week. The original wait might explain some of the difficulty. Treating the successor as already two weeks old could also obscure how the new queue works.

## Run the experiment

Use Python 3.11 and the [development dependencies](../../requirements/dev.txt) from the project root.

```sh
python -I -B benchmarks/episode_clocks.py
python -B -m pytest -q tests/test_episode_clocks.py
```

## Decide which question is observable

The simulation creates 72 original requests per scheduled visit day and plans checks at 09:00 and 17:00 on an invented UTC clock. It models one subsequent episode per original request. A visit needs a confirmed open state at that hour.

- **Reopening.** The same record must have closed earlier and then reopened. Both events must already be known.
- **Transfer.** The parent must have transferred and the successor must have opened. The link must have been received before the check and no earlier than both supporting observations. A successor can open before the parent is marked transferred. Missing, conflicting, circular or many-to-one links prevent an answer. New evidence affects later checks only.
- **Outcome.** A qualifying closure counts at the 24, 72 and 168 hour deadlines measured from the check. A further transfer or an administrative exit ends the episode and scores zero at every deadline. A competing exit wins an hourly tie. Physical repair is outside the experiment.

A visit must have continuous follow-up through day seven, even for an early closure. The full window and its reporting delay must end strictly before the relevant cutoff. The simulator independently shortens observation for about 10% of families. Incomplete visits stay in the issued count and receive no label. For example, the first synthetic fresh run schedules 12,096 visits, observes 4,241 open, issues 3,676 eligible forecasts and scores 3,327 of them.

## Learn from earlier complete observations

Six consecutive 14-day validation periods follow 112 days of simulated visits. At each period start, freeze the expanding training sample 28 days earlier. Fit the model using labels available then. Use the intervening 28 days for calibration, restricted to labels available before validation starts. The two visits from an original case stay together. Later fits may use earlier validation visits only after the same maturity checks.

The base estimate pools closure frequencies across the four invented services. Service rates borrow 48 observations from the global rate. Each service and episode type combination borrows 32 from that service. Each clock uses eight bins defined on training visits and borrows 24 observations from the matching combination. The combined model subdivides episode age by prior wait and borrows 16 from the episode-age estimate.

The clocks measure age since original filing, age since the active episode began, time since its evidence became available, and the duration of the earlier wait. All models answer the same future question. Calibration learns a single weight between zero and one for each refinement, minimizing mean squared probability error against the calibration labels by blending with the base. A common weight across deadlines preserves their order.

## Synthetic results

Mean Brier loss averages the three deadlines over scored visits. Lower is better. The table uses seed 31106. The last column shows the mean paired difference between episode age and original age across seeds 31106 through 31112.

| Synthetic process | Base | Original age | Episode age | Since confirmation | Prior wait | Episode and prior wait | Seven-seed difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh | 0.22305 | 0.22335 | 0.21118 | 0.21169 | 0.22384 | 0.21387 | −0.01082 |
| Persistent | 0.19076 | 0.16552 | 0.18498 | 0.18515 | 0.16214 | 0.17064 | +0.02150 |
| Memoryless | 0.20825 | 0.20818 | 0.20833 | 0.20829 | 0.20841 | 0.20826 | +0.00004 |

In the fresh scenario each episode independently draws a fast or slow closure clock. Slower cases accumulate among survivors. Episode age helps distinguish that mix. In the persistent scenario, a long prior wait makes a slow next episode more likely. Original age then outperforms episode age alone, and prior wait is especially informative. In the memoryless control, closure and competing rates stay constant within a service and episode type. The clocks give nearly the same scores.

The program also gives each original case equal weight in a second summary, separates the two episode types, and reports the seven-day mean forecast minus observed frequency. The confirmation and prior-wait comparisons are exploratory diagnostics. The simulated seed ranges describe sensitivity to the generator. They provide no confidence limits for Boston.

## What would support a real study?

The [tests](../../tests/test_episode_clocks.py) check time ordering, link ambiguity, missing follow-up, family separation and forecast invariance when future information changes. They independently compare generated outcomes with the conditional probability implied by the two racing clocks.

A real study would require permission, reliable event and receipt times, explicit one-to-one successor evidence, and mature outcomes for the active episode. A latest status or edit time alone cannot establish that history. Missing intervals, selective follow-up, additional handoffs and changes of recording practice need separate checks. Keep a status-only answer when the history cannot be verified. This exercise makes no change to a release, holdout or prospective evaluation.
