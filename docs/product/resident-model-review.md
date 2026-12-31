# Expanding forecasts for open reports

**Development evidence for the December 29 release.** The [live guide](cloud-guide.md) uses the selected MiniLM procedure. Its package and routing checks have a separate record. All comparisons here reuse a historical development calendar. They cannot establish how the new model will perform for future visitors.

## Why three forecast paths?

| Resident's question | Information available | Clock |
| --- | --- | --- |
| Before filing | Selected issue and proposed filing time | From the proposed filing |
| A new report is already open | Confirmed service, filing time and optional inputs | From the actual filing |
| It has stayed open for hours or days | The earlier information plus survival through the check | From the check |

A report that has already waited a week has outlasted many of its peers. To predict its next week, use earlier requests still open at a similar age. Removing a cutoff from the website alone would not teach a filing model to answer this question.

The previous language study measured five-minute survivors and the deployed selector stopped using words at one hour. We separately tested requests known open immediately, two minutes after filing and five minutes after filing. Each fit used its own at-risk cohort. The guide starts at the first observed open status. A separate conditional head can use wording through 30 days. The service must still have enough relevant historical evidence.

## What changed in the statistical comparison?

The same 15 weeks from August 3 through November 15, 2026 contributed eight chronological forecast windows. Every supervised fit used earlier mature outcomes. At each publication, stacking used previously issued predictions with seven full days of follow-up. The earlier survival reference also used partial exposure available at its cutoff. No fitted final model was scored on its training period.

The research used only earlier development records. The completed holdout and the prospective winter study remain separate. The learned text heads use a frozen [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), the same limited browser vocabulary and an earlier-only mean vector. Empty or declined wording follows the structured comparison. Training used the last encoder layer, masked mean pooling, normalization and a 160-token ceiling. The 384-dimensional encoder ran locally. [The CPU implementation](../../b311/resident_lab/mini.py) uses all six transformer layers.

### Matched results

Each row below compares the new method against the named control on the same opportunities. Intake loss averages the squared probability error at one, three and seven days from filing. The later task scores seven additional days. Positive change is a relative reduction in Brier loss. The displayed ranges resample the eight time windows together for each pair.

| Test and earlier reference | Reference loss | Candidate loss | Relative improvement | 95% window range |
| --- | ---: | ---: | ---: | ---: |
| Five-minute intake, best simple time-of-day model | 0.115652 | 0.112700 | 2.55% | 1.55% to 3.40% |
| Same intake, structured model without optional inputs | 0.114536 | 0.112700 | 1.60% | 1.09% to 2.18% |
| Same intake, filtered BERT policy | 0.113215 | 0.112700 | 0.46% | 0.29% to 0.68% |
| Later check, incumbent conditional model | 0.140669 | 0.139436 | 0.88% | 0.19% to 1.47% |

The intake alternative assumes eligible descriptions and known broad areas can be supplied. Reductions use full-precision values before rounding. The 1.60% comparison includes both the input and model changes. The 0.46% comparison also gives the new procedure access to area, so it cannot isolate the encoder alone. The old BERT route never received area. The matched MiniLM option without geography scored 0.112880. Adding the category reduced that loss by a further 0.16%. A missing or unrecognized neighborhood preserves the no-area forecast. The feature changes the tree's category input only. It does not provide current neighborhood workload. The historical Open311 projection did not reliably provide the same neighborhood label as the training table, so the guide offers a voluntary selection.

These follow-up comparisons are exploratory. The initial study reserved 20 primary comparisons, including negative controls and the visual modality. It used 20,000 paired resamples of weeks and windows and adjusted the two-sided error across that family. In that stricter test, the estimated 0.60% improvement from using filtered BERT after an hour remained uncertain. A smaller model performed better in the direct diagnostics. The 5% research target remains unmet in the headline comparison.

### Better coverage and a different question

The guide preserves an admissible weekly result. When that result is above the numerical ceiling, an eligible first-hour report can receive a 24-hour estimate from filing. An unsupported service or a probability rounded to zero does not qualify. The shorter estimate has a separate minimum for older mature reports surviving the entire first hour, including adequate counts for both outcomes. A one-day answer never contributes to measured seven-day accuracy.

For the no-word comparison, offering the 24-hour fallback at a seeded check between five and 59 minutes increased the share receiving numbers from approximately **50% to 73%**. Among the newly answered opportunities the shorter probability improved Brier loss by **3.21%** over an earlier same-service rate for the same elapsed wait and deadline. The displayed frequency was 0.61 percentage points low on average. This gain does not describe all requests. These checking times were simulated. No visitor coverage, behavior, uptake or repair outcomes were recorded.

### The role of selection

Optional inputs can change both the probability and whether it is suitable for display. On these simulated first-hour checks the structured choice yielded a number about 73% of the time. With both optional inputs available the figure was about 69%. The richer model improved the matched probabilities but did not answer the most questions. A visitor who leaves a field empty gets the matching fallback. The guide does not try different inputs automatically until one yields a number.

## What did not work?

- A broad geographic and service-family ensemble did not improve the full intake population. Extending every new estimate to unsupported categories would change both the population and the safety rules.
- Repeated landmark training helped some already supported services but did not yield a reliable all-opportunity gain. Its [scheduled weights](../../benchmarks/scheduled_landmarks.py) never redistribute a later missed visit onto earlier ones.
- An extra [weekly recalibration](../../benchmarks/weekly_calibration.py) failed to improve loss. It is excluded. First-hour weekly displays with words met the mean three-point calibration check, while some intervals extended beyond it.
- A transfer from the original queue and the remaining work in a successor queue are different events. A five-minute transfer-risk learner did not beat its earlier service control at seven days. Reliable successor links and reopening times were absent. The [episode simulation](episode_clocks.md) illustrates why reusing the original clock can mislead.
- A historical timestamp and the latest public text cannot establish exactly what appeared at filing. Staff notes, after-work images, identities, addresses and precise locations are excluded from the forecast. The [visual weight experiment](../../benchmarks/visual_gate.py) treats later uploads as unavailable until their time arrives.

## Does adding an image help?

The [photo comparison](photo-replay.md) tested availability, image content, shuffled inputs and timing against the same earlier predictions. In a secondary MiniLM comparison, the visual blend lowered mean unrounded loss from 0.112700 to 0.112325 at five minutes and from 0.139436 to 0.139038 at later checks. A controlled diagnostic pointed to service eligibility as one reason the original, broader blend underperformed. The study did not establish a benefit after rounding or meet every coverage and calibration criterion. The guide keeps the existing structured model with optional wording and neighborhood.

## Review and verification

The first implementation matched “tree” inside “street” in some issue labels. It also retained early training observations whose reference conditional denominator was undefined. We fixed word boundaries and ambiguous names, removed invalid training observations and repeated the affected fits in a separate namespace. Independent checks confirmed identical evaluation rows, labels and clock eligibility. Only corrected estimates appear here.

The [two-clock training example](../../benchmarks/mini_training.py) reconstructs the service-specific regularized heads and time-ordered mixture weights using invented numbers. It checks them against the actual serving calculation, including exact structural fallback when words are absent. The [generated landmark experiment](landmark-replay.md) and [tests](../../tests/test_mini_forecast.py) exercise the numerical routines without resident data. The fitted release uses protected aggregate arrays and a separately authenticated purpose. The source repository contains neither the training records nor the fitted model. The synthetic exercise checks implementation and the historical replay compares methods. Only separate future data could establish performance after release.
