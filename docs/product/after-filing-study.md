# Earlier BERT study of report wording

**The historical intake ensemble reduced mean Brier loss by 1.54% against the existing intake model.** The reduction was 2.49% against the strongest simple service-and-clock comparison. The original 5% goal was missed. The first public version added a vocabulary restriction and visitor consent. The [newer MiniLM study](resident-model-review.md) replays the browser filter, compares the encoders on the same cases and covers both clocks. Neither has a fresh prospective accuracy measurement.

## Separate the questions

A request that has already left the original queue by minute five cannot benefit from information first available at minute five. Restrict the intake comparison to still-open requests with no competing exit at that instant. Predict whether Boston marks the original case closed by 24, 72 and 168 hours **from filing**. A handoff before closure counts as a competing exit. The event does not establish whether the work was completed.

A person who has already waited 12 hours needs a different denominator. Only reports still open after comparable waits belong in the comparison. The [conditional model](../../b311/resident_lab/conditional.py) asks about the seven days **following the check**. A comparison for the first week from filing cannot justify subtracting 12 hours from a predicted wait.

## What changed in training?

1. **Reconstruct available history.** Use prior compatible service histories for a structured reference. Keep training, fitting the combination and scoring separated by time. The eight intake scoring windows covered August 3 through November 15, 2026. About 57,100 historical filings qualified. No reserved historical or winter outcomes enter this comparison.
2. **Build controls before adding words.** Include the established blend of LightGBM interval probabilities with counts, a service and time-of-day estimate, a structured correction and an indicator for usable text. This separates the value of having a description from the value of what it says.
3. **Encode the description locally.** A bounded historical study used the documented [Open311 interface](https://311.boston.gov/open311/docs). Match service, filing clock and reference. Exclude conflicts and administrative wording, filter common identifiers and suppress later copies of sufficiently long repeated descriptions. These filters cannot prove anonymity or recover an earlier version of an edited description. No original resident text is included here.
4. **Fit the prediction heads.** A frozen [BERT base uncased encoder](https://huggingface.co/google-bert/bert-base-uncased) produces a pooled 768-dimensional representation. Fit the clock, availability and language corrections with offsets, L2 regularization and partially pooled service effects. The supervised heads and ensemble weights are trained. The transformer weights remain fixed.
5. **Combine predictions out of time.** Fit nonnegative weights that sum to one, shared across all three deadlines. The fitting data are earlier predictions with complete follow-up strictly before the next publication. A squared penalty pulls the weights toward the established model. The first window and cases lacking earlier support retain the reference in this comparison. For public answers, the [eligibility checks](../../b311/resident_lab/answers.py) can still withhold a number.

[Model inputs](../../b311/resident_lab/inputs.py) · [Mixture and ordering](../../b311/resident_lab/ensemble.py) · [Inference](../../b311/resident_lab/predict.py) · [CPU example on generated inputs](../../benchmarks/after_filing.py)

## Compare paired predictions

Every comparison uses the same eligible requests within a question. Loss is the mean squared probability error across the stated horizons. Relative reduction is 100 times one minus the ratio of challenger to comparison loss. The new intake model scored **0.1127702**. It improved over the intake reference in seven windows, with a designed tie in the first.

| Intake comparison | Comparison loss | Relative reduction | Interval by calendar week | Interval by whole window |
| --- | ---: | ---: | ---: | ---: |
| Best simple service and time-of-day model | 0.1156517 | 2.49% | 1.12% to 3.79% | 0.88% to 3.70% |
| Existing intake model | 0.1145363 | 1.54% | 0.79% to 2.39% | 0.66% to 2.69% |
| Structured ensemble | 0.1142981 | 1.34% | 0.81% to 1.89% | 0.64% to 2.07% |
| Text availability alone | 0.1140695 | 1.14% | 0.71% to 1.55% | 0.58% to 1.70% |
| Shuffled language | 0.1140311 | 1.11% | 0.68% to 1.51% | 0.56% to 1.65% |

The two paired bootstrap analyses used 10,000 draws each, once over 15 calendar weeks and once over eight windows. Both used the prespecified 12-contrast Bonferroni adjustment within that analysis, giving approximately 99.58% per contrast. There are only eight whole windows. Neighboring periods may be dependent. The intervals condition on the fitted predictions, omit variation from retraining and cannot correct for repeated development on the same calendar.

**Calibration is a remaining concern.** Loss fell at all three deadlines, yet the average prediction minus the observed closure rate moved from +0.510 to +0.756 percentage points at day seven. Pooled results can hide differences across services. An eligible prediction can still be unfit for display.

The age-aware challenger scored 0.1395754 against 0.1406688 over about 21,700 simulated observations of already-open cases. Its 0.78% improvement had a whole-window interval from −0.30% to +1.50%. That result did not justify replacing the waiting model.

## Why leave photographs out?

A separate experiment compared local CLIP image features with a richer language route. About 28% of evaluation opportunities provided usable pixels. Multiple attachments did not increase a request's weight. The timing rule allowed the original upload within five minutes on either side of filing with both clocks checked. A later upload can be a feature of a later forecast. It cannot stand in for what was available at filing.

The combined route scored 0.125310 against 0.122344 for language, a 2.42% increase in loss. The adjusted interval for improvement ranged from −7.35% to +0.69%. Correctly paired images did not clearly beat shuffled images. Input availability, selection and routing also differed. The result cannot establish that photos generally hurt prediction. A promising earlier exploratory mixture used image-related information and was selected after examining results. Its 3.57% gain over a simple comparator cannot be attributed to the text-only policy.

A [later matched study](photo-replay.md) expanded timing, tested availability separately and held the earlier image expert fixed while restricting where it could contribute. It found a modest signal on eligible opportunities but did not clear the checks for a resident display. The current intake policy excludes images and photo availability. The [visual increment experiment](visual-increment.md) tests missing feedback, late uploads, duplicate reports and distribution shift using generated tiles. The [input-monitoring counterexample](../../benchmarks/visual_alarm.py) explains why even an unchanged feature distribution can conceal a reversal.

## What evidence is still missing?

A defensible future comparison would record original input availability at the declared prediction time, match the real permission and opt-out rules, account for every eligible report including those without text, evaluate withheld answers explicitly and use fresh mature outcomes. It would need a separately approved protocol. Neither a public software demonstration nor the frozen winter extension can provide that evidence.
