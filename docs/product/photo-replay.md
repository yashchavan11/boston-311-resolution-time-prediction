# Does the picture add information?

The resident guide uses structured history, optional filtered words and an optional neighborhood at intake. It neither requests images nor uses an attachment indicator. This research asks whether the pixels could improve a forecast on top of that information.

A useful picture could distinguish a small defect from a major obstruction. But the decision to attach a photo can itself reflect the type or severity of a problem. [CLIP](https://proceedings.mlr.press/v139/radford21a.html) learns visual representations aligned to language. It has no built-in knowledge of Boston's inspection schedules or closure policy. In other tasks, [Wang and colleagues](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_What_Makes_Training_Multi-Modal_Classification_Networks_Hard_CVPR_2020_paper.pdf) found that modalities can overfit at different rates. These observations motivate controls. They cannot explain a Boston result on their own.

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
