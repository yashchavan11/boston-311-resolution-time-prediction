# Does the picture add information?

The resident guide uses structured history, optional filtered words and an optional neighborhood at intake. It neither requests images nor uses an attachment indicator. This research asks whether the pixels could improve a forecast on top of that information.

A useful picture could distinguish a small defect from a major obstruction. But the decision to attach a photo can itself reflect the type or severity of a problem. [CLIP](https://proceedings.mlr.press/v139/radford21a.html) learns visual representations aligned to language. It has no built-in knowledge of Boston's inspection schedules or closure policy. In other tasks, [Wang and colleagues](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_What_Makes_Training_Multi-Modal_Classification_Networks_Hard_CVPR_2020_paper.pdf) found that modalities can overfit at different rates. These observations motivate controls. They cannot explain a Boston result on their own.

**Main finding.** For the [MiniLM comparison](#applying-the-public-service-rules-and-minilm), adding images reduced five-minute loss by 0.33%. A separate [check on service eligibility](#what-explains-the-sign-change) helped explain why a broader image model did worse. Evidence for the rounded answer remained insufficient. The public model is unchanged.

## Test the implementation

From the [development environment](../reproducing.md#environment), run

```sh
python -I -B benchmarks/photo_replay.py
python -B -m pytest -q -p no:cacheprovider tests/test_photo_replay.py tests/test_photo_offset.py tests/test_visual_gate.py
```

The [CPU example](../../benchmarks/photo_replay.py) generates an invented population. It gives severity a deliberate effect on whether a picture appears, what the picture encodes and how quickly a record closes. The program fits the same partially pooled logistic objective as the [language example](../../benchmarks/mini_training.py). Synthetic vectors occupy 384 language and 512 visual coordinates. It needs no encoder download, network access or private files. The checks deliberately alter hidden labels and unobservable vectors to detect leakage.

| Column or row | Question |
| --- | --- |
| All | What changes if cases with no useful photo stay in the denominator? |
| Paired | What changes among those with both usable words and a usable picture? |
| Words | How good is the structured and optional language reference? |
| Flag | Does knowing a timely, usable picture exists help? |
| Pixels | Does a model that also receives the visual vector help? |
| Shuffled | Does pairing the right visual representation matter? |
| Always | What happens if the image expert replaces the reference whenever possible? |

The [earlier toy experiment](visual-increment.md) covers missing follow-up, duplicates, outages and reversals. This exercise checks the actual forecasting calculations on generated inputs. Neither measures resident accuracy.

## Historical development protocol

The protocol was recorded locally before measuring this round of image comparisons. The historical calendar has informed earlier decisions. These are exploratory comparisons with one check per original report for each task. No prospective outcome, completed holdout or visitor input contributes to the study.

**Observation time.** An image need not have the exact timestamp of the filing. The earliest unique lead must agree with the filing's two clocks within five minutes before through an hour after the opening. A picture becomes eligible only when its delay on both clocks has elapsed. A picture added at minute six cannot inform a check at minute five. Repeated links and near-identical pictures are removed in filing order. If an earlier report's upload arrived later, that retrospective rule can suppress a duplicate before the upload was visible. A later version of a record may also differ from what a visitor would have seen.

**Cohorts.** Compare reports open at five minutes on the mean of closure losses at days one, three and seven from filing. Separately evaluate a check between one hour and 30 days, scoring the following week. Checks at two and thirty minutes are diagnostics. Keep transfers distinct from closures. Preserve the reference exactly when the image is unavailable or ineligible. All supervised training needs fully mature labels before publication.

**Controls.** The original experiment adds a visual expert to a historical BERT, service and location ensemble. The follow-up uses the [selected MiniLM procedure](resident-model-review.md) and its public service eligibility. Each comparison rebuilds earlier fits. The public model is never run on its training outcomes for scoring. The area-free MiniLM sensitivity changes the reference at intake. At later checks neither reference includes geography. In both experiments, the image expert can learn from earlier clock and language features. A matched control gets only an extra availability flag. The permutation shuffles only earlier eligible training images within the same service, observation week and wording status. The test pairing stays intact.

**Learning the weight.** The [visual gate](../../benchmarks/visual_gate.py) uses issued predictions with complete earlier follow-up. Fewer than 100 eligible predictions leave the reference unchanged. A service gets its own weight after 200 eligible observations, shrunk toward the overall weight with 200 observations of prior strength. All deadlines share one weight. The original four comparisons against the reference and flag belong to a family of 20. Use paired resampling of the 15 weeks and eight evaluation windows separately. An improvement must survive both checks.

**Holding the reference fixed.** Replacing an entire head can discard useful baseline information. The [offset experiment](../../benchmarks/photo_offset.py) keeps the existing log odds and learns only a correction, with ridge penalty 32. Endpoints of zero and one stay fixed. Require 500 earlier photo-eligible, fully mature forecasts already issued out of time. Compare real pairings with the unchanged reference, an intercept-only correction and shuffled training images, at both clocks. Use a separate six-contrast adjustment. No retention of the fitted image corrections.

**Interpretation.** A gain against a reference alone could come from who submits a usable photo. A defensible case for pixels also needs evidence against the flag and shuffled controls, useful behavior among affected reports and confirmation on fresh data. Never substitute an attachment count for a visual result. No model, comparison or permission in this research changes the live product.

## What happened on historical reports

**Data boundary.** One rate-limited historical pass covered all planned listing windows. It used 322 listing requests, stopped at 24,500 lead-image requests and accounted for about 6 GiB of response bodies. Approximately 23,000 lead pictures passed decoding and duplicate checks across development history. The figure includes training material. It is neither the size of a test set nor a complete census of eligible images. The timing and support screens reduced availability again at each check. Raw media and descriptions stayed in memory. Local encoders generated temporary protected features.

### Original BERT and location ensemble

The reference here is the earlier combined research ensemble, which can use service-family and geographic fallbacks beyond the public roster. Its loss differs from that of the browser's older filtered BERT policy. Both comparisons use the same rows and deadlines within each pair. A positive value means a reduction in Brier loss. The interval resamples the eight chronological windows, adjusting for the family of 20 planned comparisons.

| Check and reference | Reference loss | CLIP loss | Relative change | Adjusted window interval |
| --- | ---: | ---: | ---: | ---: |
| Five minutes, no picture | 0.114346 | 0.118197 | −3.37% | −15.06% to +1.89% |
| Five minutes, availability flag | 0.116703 | 0.118197 | −1.28% | −5.68% to +0.94% |
| Later week, no picture | 0.140731 | 0.141039 | −0.22% | −2.84% to +1.54% |
| Later week, availability flag | 0.140977 | 0.141039 | −0.04% | −1.10% to +0.61% |

The five-minute image route beat the no-picture reference in five windows and tied in one. There was no past paired evidence to change the first window. Larger losses in the other two outweighed the gains. Always using the image expert when available raised pooled loss by 5.90%. The gated version reduced that cost but still trailed shuffled training images by 1.57%. The same comparisons at two and thirty minutes showed no dependable benefit. Neither did coarse image descriptors or the CLIP text–image agreement score. These observations show why a result can worsen with more inputs. They cannot tell us which visible details caused the change.

The study reported only comparisons passing the joint disclosure checks. Missing estimates, including protected subset results, are unavailable. The checks verified exact preservation of the reference when an image could not be used.

### Applying the public service rules and MiniLM

The later, exploratory comparison retains every observation in each denominator and changes a prediction only on the eligible public route. The reference at intake includes the optional broad neighborhood where known. Waiting forecasts have no area term. Intervals below are individual 95% ranges from resampling whole windows. They are less conservative than the adjusted intervals in the previous table.

| Check and reference | Reference loss | Gated image loss | Relative reduction | Window interval |
| --- | ---: | ---: | ---: | ---: |
| Five minutes, MiniLM policy | 0.112700 | 0.112325 | 0.33% | 0.17% to 0.54% |
| Five minutes, availability flag | 0.112543 | 0.112325 | 0.19% | 0.06% to 0.36% |
| Five minutes, shuffled training images | 0.112495 | 0.112325 | 0.15% | 0.04% to 0.30% |
| Later week, MiniLM policy | 0.139436 | 0.139038 | 0.29% | 0.13% to 0.48% |
| Later week, availability flag | 0.139180 | 0.139038 | 0.10% | 0.03% to 0.20% |
| Later week, shuffled training images | 0.139167 | 0.139038 | 0.09% | −0.01% to 0.19% |

The intake gain was 0.000375 in absolute Brier units. Correct pairing added information over the flag in this replay. Its later advantage over shuffled training images remained uncertain. A model using pixels without wording failed the stability test at both clocks. Enabling all eligible photo experts without learning their weight produced slightly better point estimates in this comparison. Selecting that option after seeing results would need new evidence.

In the fixed-reference correction, the estimated reductions were 0.20% at intake and 0.11% for the later week. Their six-comparison adjusted window intervals were −0.08% to +0.37% and −0.38% to +0.46%. Neither met the prespecified requirement to beat all three controls. The original image comparison, this MiniLM sensitivity and the fixed-reference test answer different questions. Their gains cannot be added.

### What explains the sign change?

A post-hoc check held the original BERT image expert and the original comparison fixed. It changed only which opportunities could contribute to the blend's weight and receive that blend. Restricting both to the supported public route moved the five-minute change from **3.37% worse to 0.69% better**. The same restriction changed the later comparison from 0.22% worse to 0.38% better. All other requests retained the original forecast and stayed in the loss calculation.

| Check and fixed starting point | Starting loss | Restricted blend | Relative reduction | Adjusted window interval |
| --- | ---: | ---: | ---: | ---: |
| Five minutes, original reference | 0.114346 | 0.113561 | 0.69% | 0.34% to 1.03% |
| Later week, original reference | 0.140731 | 0.140200 | 0.38% | 0.14% to 0.59% |
| Five minutes, MiniLM reference | 0.112700 | 0.112110 | 0.52% | 0.23% to 0.78% |
| Later week, MiniLM reference | 0.139436 | 0.139001 | 0.31% | 0.04% to 0.58% |

The last two rows keep the earlier BERT image expert but change the starting forecast to MiniLM. The six-comparison adjustment also includes two checks that changed the language encoder and which training rows could contribute visual features. Those combined changes did not produce additional gains. This makes the population receiving the blend a credible explanation. The analysis cannot isolate the encoder's effect or establish how a future queue will behave. It was motivated by the first results and needs a fresh test.

### Does it improve the answer a resident sees?

The deployment question is harder than lowering unrounded loss. At five minutes a forecast can move from a week to the first day, cross a display limit, or give the same rounded answer. During a longer wait, the weekly question is conditional on being open at the check.

The follow-up applied the existing deadline selector to each side of the gated MiniLM comparison. For a fair rounded score, both sides had to show the same deadline. We checked the first-day and weekly calibration separately, including the image-eligible population, and tested for a drop of more than one percentage point in numerical coverage. The full set of checks did not pass at either clock. The all-case first-day calibration check passed, but the analysis could not verify all subgroup and weekly uncertainty requirements. No jointly disclosable matched rounded score was available. An inconclusive result cannot establish either a benefit or harm to residents.

**Decision.** Leave photos and attachment indicators out of public inference. An image trial worth pursuing would first capture when the original picture was visible, use a separately reviewed consent and processing design, and test the exact display rule against the concurrent fallback on new opportunities. No current winter comparison can establish this. The historical pass is closed. Temporary numerical features, image representations and individual predictions from this pass were removed after verification.
