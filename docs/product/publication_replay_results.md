# M3. The early-clock gain survives a stricter historical replay

**Decision.** Seek a separate forward study of an eight-hour estimate for new filings. Keep the current service and the registered winter protocol unchanged. The primary target of 5% less loss than the strongest simple method remains unmet.

This replay asks how much a finer forecast clock adds after refitting the joint trees using only information that could have arrived by the scheduled cutoff. It uses exactly the same development period as [M2](clock_blend_results.md). The new result is a robustness check. The calendar choice was already informed by this period.

## Recorded closures

Each estimate concerns a qualifying recorded closure. Hand-offs compete with closure. The primary loss is the average squared error at 1, 3 and 7 days on a common seven-day mature cohort. Eight elapsed hours is a separate question on its own eligible population.

| Population | Requests | Best simple | Matched incumbent | Clock blend | Reduction vs simple, paired 95% interval | Reduction vs incumbent, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary, initial support | 45,827 | 0.115060 | 0.114964 | 0.114582 | 0.42% (0.06–0.76) | 0.33% (0.17–0.52) |
| Primary, all | 57,721 | 0.114921 | 0.113761 | 0.113497 | 1.24% (0.40–1.98) | 0.23% (0.08–0.41) |
| Eight hours, initial support | 50,328 | 0.156169 | 0.160607 | 0.151774 | 2.81% (1.84–3.80) | 5.50% (4.80–6.24) |
| Eight hours, all | 62,902 | 0.157013 | 0.159479 | 0.152547 | 2.84% (1.39–4.22) | 4.35% (3.57–5.20) |

The simple methods differ. Time slot, neighborhood and recency led the six counting controls on the primary measure. Day kind, part of day and neighborhood led at eight hours. The matched incumbent uses the same fresh tree fits as the proposed blend, paired with the original time-slot curve. The reported support populations precede the service restriction and the eight-hour estimate has no live coverage.

**Eight hours.** The absolute change was −0.004395 against the simple model and −0.008833 against the matched incumbent. The fixed blend improved against both in all eight windows. With two-week blocks the reductions were 1.71–3.92% and 4.90–6.05% respectively. The trees alone scored 0.153723. The blend’s smaller gain against that stronger component highlights how much of the incumbent comparison comes from replacing its coarser clock.

At eight hours ten-band calibration error fell from 4.64 to 2.83 percentage points. The average forecast was within 0.03 percentage points of the observed rate. Rounding to tenths still gave loss 0.152720 against the simple method’s 0.157152 and the incumbent’s 0.161570. This is a simulation of a displayed probability. No resident received it.

**Primary.** Both comparisons improved together in seven windows. The absolute gain over simple counts was only 0.000479. Ten-band calibration error went up at all three horizons. At one day it rose from 1.13 to 1.53 points. At seven days the blend overestimated closure by 1.07 points on average. This trade-off argues against adopting the model on the primary endpoint even if a narrow interval excludes zero.

**Delay.** Delaying prediction inputs by one publication raised the blend’s eight-hour loss to 0.152966 on initially supported requests. Its relative gain against the delayed simple comparator fell to 2.17%. Its gain against the delayed incumbent grew to 6.28% because the incumbent lost more accuracy. We kept every evaluation row to isolate the delay effect. Actual abstention can increase if support or freshness is rechecked on the delayed source.

## What changed and what remains uncertain

- Each Monday fit uses the preceding Sunday’s 08:30 Boston cutoff. The opening clock and holiday features stay local. State accumulation and label maturity run on elapsed UTC time. The test suite covers a spring-forward closure after the cutoff, a first appearance exactly at cutoff, and a neighborhood first observed later.
- Each fold determines migration and legacy reliability on the file available to that fit. The 60-day recording check requires three consecutive mature months. Source-specific recording ends cap exposure. The new and legacy data use the existing mapping and source indicator. No service exceeded the 5% regression tolerance among the assessed services with at least 200 eligible cases.
- The historical support and availability assumptions remain a simulation. Later revisions, missing records, related incidents and previously changed statuses cannot be reconstructed from one file. The stress test changes the state at inference only. The eight-hour interval uses 16 filing weeks, the primary interval 15. Four thousand bootstrap resamples cannot create additional independent weeks.
- The [plan](publication_replay_plan.md) was fixed at `da3e103` and run with `7673253`. Eight sequential 400-round fits took 909 seconds in total with ten threads. The complete run took 933 seconds. This is a local research cost. It does not demonstrate the production training budget on four cores.

## Verification

The [stored evidence tests](../../tests/test_publication_results.py) check all 24 shared control scores against M2, candidate arithmetic, populations, uncertainty fields, eligibility and the decision. Reproduce with the pinned local cache using `python -B -m benchmarks.new_modeling.publication_replay --development`. Use `python -B -m pytest -q tests/test_publication_fit.py tests/test_publication_replay.py tests/test_publication_results.py` for synthetic and aggregate checks without fitting on City data.

[Scores](../../reports/new_modeling/publication_replay/scores.csv) · [Pairs](../../reports/new_modeling/publication_replay/comparisons.csv) · [Calibration](../../reports/new_modeling/publication_replay/calibration.csv) · [Decision](../../reports/new_modeling/publication_replay/decision.csv) · [Provenance](../../reports/new_modeling/publication_replay/provenance.csv)
