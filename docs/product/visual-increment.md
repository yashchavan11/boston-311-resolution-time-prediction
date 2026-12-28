# Can a picture improve a forecast when follow-up is incomplete?

## Study plan, fixed before the first run

This is a generated-data experiment. It measures a decision about how much weight to give a visual correction when some past outcomes cannot be verified. All channels, observations and labels are invented in memory. There is no evidence here about Boston performance, visual understanding, permissions or deployment readiness.

From the project root with Python 3.11 and NumPy installed, run

```sh
python -I -B benchmarks/visual_increment.py --verify
python -I -B -m unittest discover -s tests -p test_visual_increment.py
```

The [experiment](../../benchmarks/visual_increment.py) accepts no data or seed arguments. It prints aggregate evidence only. The [tests](../../tests/test_visual_increment.py) use separate invented examples.

## One paired population per seed

Use 32 independent PCG64 seeds, 43001 through 43032 inclusive. Reserve 42997 for testing. Generate each seed once and share its draws across all arms and scenarios. Do not replace any seed, change the design after measurement, tune on future weeks or alter the target after a failure.

Each population contains 24 Monday-start weeks, 64 original filings per day. Every filing is still at risk five minutes later. Independent fair bits represent service S, afternoon filing A, a difficulty word T and unobserved severity H. Filing times are 09:00 or 15:00. Closure by one day has probability

```text
0.35 + 0.11 S − 0.06 A − 0.08 T + 0.17 (1 − 2 H).
```

The cumulative probabilities at days three and seven add 0.13 and 0.26 to the first probability. One uniform draw chooses a closure interval, a competing handoff with probability 0.06, or no exit by day seven. The latter two have all-zero closure labels. These are recorded outcomes, with no repair target.

An image is offered with probability 0.82 for high severity and 0.48 otherwise. Among offers, 10% arrive at minute six, the rest at minute five. Independently 12% are unusable. Only the timely, usable first image qualifies. Its generated 8×8 grayscale tile contains a randomly positioned bright square of width two or four. Infer its bit from occupied area. The text model knows whether an image qualifies. This separates the information in the pixels from selective submission.

| Scenario | Fixed change |
| --- | --- |
| Stable cue | The bit matches severity with probability 0.89. At maturity, 2% of follow-ups are unresolved independently. |
| No cue | The bit is an independent coin. All else matches stable. |
| Selective loss | As in no cue. For available images whose fast/slow implication disagrees with closure by day three, the unresolved probability rises to 0.55. |
| Reversal | As in stable until week 16, then cue reliability becomes 0.11. |
| Outage | As in stable until week 16, then no images are offered. |
| Duplicate stress | As in stable. Every second incident has a second filing nine days later with a misleading replacement. All duplicate reports must be ignored, including across folds. |

## Estimation and information boundary

At each Monday from week 6 through 23 (zero based), fit expanding estimates using only original filings whose entire seventh day has elapsed strictly before midnight. Apply the same embargo to early closures and handoffs. Unresolved labels are invisible to the learners. Earlier issued forecasts first become eligible for weighting after this same embargo. Weeks 16–23 form the evaluation period. Scheduled updates may use mature records from earlier evaluation weeks. No same-week adaptation is allowed.

Fit the text and structured reference p as cumulative rates for each (S, A, T, usable image) cell, shrunk by 12 observations toward the pooled rate. Fit the image candidate q on the same complete-label history, shrinking each finer cell by 12 observations toward p. Use q = p for absent, late and unusable images. No labels, model parameters or data from another seed enter either estimate.

Compare the reference, full correction, ordinary fitted blend and conservative fitted blend. With d = q − p, each forecast is p + w d. Use one weight across all three deadlines. Minimize the sum of earlier filing-level mean Brier differences plus a penalty of w². For fully observed outcomes the difference is quadratic. For unresolved labels take its maximum over the four possible cumulative outcomes 000, 001, 011 and 111. Since w is nonnegative, only the linear term needs maximizing.

```text
A = sum of (d · d) / 3
B = sum of max_y [d · (p − y)] / 3
w = clip(−B / (A + 1), 0, 1)
```

The ordinary rule drops unresolved labels from both sums. The conservative rule includes them in both. Either rule falls back to zero with fewer than 100 earlier mature, image-eligible forecasts with observed labels or no variation in d. The bound applies to the accumulated training predictions. It makes no guarantee about future drift.

## Evidence and stop rules

The evaluator alone scores the full later cohort, including the simulated hidden outcomes. Average squared error equally over the three deadlines and then over filings. Report conservative minus comparator. Negative favors the conservative blend. Use the 32 paired seed means as independent units. For the four planned contrasts use mean ± 2.70 Monte Carlo standard errors (sample standard deviation divided by √32). This is a conservative rounding of the Bonferroni two-sided Student t critical value for 31 degrees of freedom and 5% familywise error. The approximation describes variation in this simulator.

Require the entire interval below each prespecified margin.

| Scenario | Comparator | Upper limit required |
| --- | --- | ---: |
| Stable cue | Text and structure | −0.001 |
| Selective loss | Ordinary blend | 0 |
| No cue | Text and structure | +0.0005 |
| Reversal | Text and structure | +0.0005 |

The margins are engineering challenges in Brier units. A failed margin remains a failed test. Report all four even on failure. Also report each arm’s mean loss, the share of later opportunities with a changed rounded weekly answer (nearest tenth, ties upward), and mean fitted weights as descriptive diagnostics. Outage must give exact fallback. Duplicate stress must reproduce stable predictions. Invalid chronology, incomplete populations, nonfinite or unordered probabilities and failed identities invalidate the run. A completed verification checks software invariants independently of the performance verdict.

## Observed simulation results

**Three criteria passed. The reversal criterion failed.** The study cannot support a general claim of safe improvement. The methods above were fixed before measurement. The SHA-256 digest of that section, starting at the document title and ending with its final newline in UTF-8 with LF line endings, was `b275f067a87823de22e9a5db171aba919935f935226dfdaa2c7d268c50e8b7ab`. This records the local design and provides no independent timestamp.

Each scenario has 3,584 later opportunities per seed. Means are paired within each generated population. In the table, Text includes structured context and availability, Full uses the visual estimate wherever eligible, Ordinary fits on verified outcomes, and Robust uses the conservative weight. Changed compares the two weekly answers from Robust and Text after rounding to tenths, before any product rules.

| Scenario | Text | Full | Ordinary | Robust | Changed | Mean ordinary weight | Mean robust weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stable cue | 0.22997 | 0.22227 | 0.22229 | 0.22238 | 47.5% | 0.978 | 0.904 |
| No cue | 0.22997 | 0.23011 | 0.22996 | 0.22996 | 0.1% | 0.092 | 0.014 |
| Selective loss | 0.23004 | 0.24032 | 0.24011 | 0.23004 | 0.0% | 0.989 | 0.000 |
| Reversal | 0.22997 | 0.24629 | 0.24112 | 0.23960 | 26.3% | 0.641 | 0.556 |
| Outage | 0.23332 | 0.23332 | 0.23332 | 0.23332 | 0.0% | 0.978 | 0.906 |
| Duplicate stress | 0.22997 | 0.22227 | 0.22229 | 0.22238 | 47.5% | 0.978 | 0.904 |

| Planned comparison | Mean difference | Adjusted interval | Decision |
| --- | ---: | ---: | --- |
| Stable cue vs Text | −0.007584 | −0.008112 to −0.007057 | Pass |
| Selective loss vs Ordinary | −0.010069 | −0.010697 to −0.009440 | Pass |
| No cue vs Text | ≈0 | −0.000004 to +0.000003 | Pass |
| Reversal vs Text | +0.009631 | +0.008925 to +0.010336 | Miss |

Under selective loss, pictures have no real incremental signal. Missing outcomes make them look helpful to a learner that sees only complete cases. The conservative rule largely removes that error. In the stable world it also gives up a little of the available gain. During an outage even a large historical weight has zero effect because the two forecasts are identical.

An abrupt reversal changes the relationship the model learned. A safeguard for missing past labels cannot anticipate this change. The reversal still raises loss substantially, even though the ordinary blend fares worse. More simulated cases cannot establish whether this happens in a real setting.

A future real comparison would require independently approved inputs with original version and receipt times, an unchanged text policy and a matched photo-availability control. Measure the actual rounded decision, coverage and calibration on fresh, fully observed weeks, including requests without a usable image. Keep any historical or registered evaluation separate.

## Follow-up after the reversal failure

**Can a drift alert catch a harmful change before outcome labels arrive?** The [analytical example](../../benchmarks/visual_alarm.py) shows why a change in input frequencies alone is insufficient. This separate calculation was motivated by the failure above. It does not alter the four original tests.

Run `python -I -B benchmarks/visual_alarm.py`. The [checks](../../tests/test_visual_alarm.py) independently enumerate outcomes and verify the loss calculation. The example gives the monitor unusually favorable conditions. It knows the exact population frequency before the shift. Predictions are fixed at the correct pre-change conditional means, with or without the tile, and each new filing is independent.

Among eligible images the severe share is 41/65. The probability of seeing the large square is 60.2%. Construct a new world where the large square is less common in severe cases. Make its probability 0.3554/0.82 for severe cases and 0.89 otherwise. The visible rate stays exactly 60.2%. The joint distribution of observed context, eligibility and tile also stays the same. The hidden relationship with closure changes sign.

Let the old mean forecast with context and eligibility be $p$ and let the tile change it by $d$. In the hidden world the true mean is $p-(24/41)d$. Adding a fraction $w$ of the old correction increases expected Brier loss by $(w^2+48w/41)d^2$. Any positive weight on a nonzero correction now hurts. A detector that sees only inputs has exactly its original false-alarm probability.

For illustration, turn off the visual term after a week with at least 100 qualifying images and a change exceeding ten percentage points. An alarm affects only subsequent weeks. The table integrates over the weekly image count and the number of large squares, with no simulation or fitted model in this follow-up. Each row uses eight weeks of 448 filings. Differences are mean Brier loss relative to text plus availability.

| Population | Weekly alarm probability | Expected active weeks | Always on | With alarm |
| --- | ---: | ---: | ---: | ---: |
| Stable | 0.1842% | 7.95 | −0.008197 | −0.008144 |
| Reversal that changes image frequency | 99.9206% | 1.00 | +0.026014 | +0.003254 |
| Hidden reversal | 0.1842% | 7.95 | +0.017793 | +0.017679 |
| Benign change in image mix | 99.9206% | 1.00 | −0.009620 | −0.001204 |

The last row changes the tile frequency but keeps the conditional outcome law for each observed input. Even a very sensitive alert can suppress useful predictions. Monitor the data pipeline immediately, then test performance against actual mature outcomes and a concurrent fallback. Neither this toy alarm nor the real service's latency metrics can establish resident accuracy.
