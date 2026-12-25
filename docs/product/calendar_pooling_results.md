# M9 · When a shared clock pattern helps and when it hurts

**All results here are invented.** No Boston cohort was opened. The [feasibility review and fixed design](calendar_pooling_design.md) at [250cf8e](https://github.com/yashchavan11/boston-311-resolution-time-prediction/commit/250cf8e99c5ea924d4edacfe85cce2bd5e9dfcab) preceded the exercise. The earlier historical all-service check cannot become complete by changing only the probabilities. This exercise therefore has no candidate advancement path.

## Control experiments

The [generator](../../benchmarks/new_modeling/calendar_pool_example.py) makes a hypothetical week, a complete observation period and a later week whose closure probabilities are known. All three methods see the same training outcomes. Every calendar cell and service has the same weight in the future population, including the service omitted from training.

| Invented scenario | Service counts | Separate clock fits | Shared clock fit |
| --- | ---: | ---: | ---: |
| Stable, partially shared pattern | 0.222510 | 0.199683 | **0.196926** |
| No clock effect | **0.215884** | 0.218752 | 0.216408 |
| Clock effect reverses | **0.222510** | 0.294739 | 0.299267 |

These are expected mean Brier scores at one, three and seven days, averaged over eight seeded training draws. Lower is better. For a hypothetical true probability *q* and a forecast *p*, the expected loss is *q*(1 − *q*) + (*p* − *q*)². The first term remains even when the forecast is perfect. Enumerating the known probabilities removes the need for a noisy sample of future outcomes.

The stable scenario deliberately favors partial pooling. With no calendar signal, fitting a clock introduces estimation noise. Reversing the effect gives a much larger loss, even though the service mix and filing opportunities are unchanged. The same trained model that won in the stable scenario performs worst after reversal. These effects are properties of the example, with no estimate of how often such changes happen in Boston.

## Protect the primary horizons

Consider a generated forecast of 0.8, 0.2, 0.6 and 0.7 at eight hours and one, three and seven days. Suppose a qualifying closure occurs between day one and day three. The first probability exceeds the second. A joint repair by least squares replaces the first two with 0.5. Mean squared error across all four points falls from 0.2325 to 0.1875, while **the primary three-point score worsens from 0.0967 to 0.1667**.

Projecting only the primary points first, then capping the auxiliary prediction at the repaired one-day probability, preserves their score here. More generally, the vector of three cumulative outcomes is nondecreasing. Its squared distance to the Euclidean projection of the primary predictions onto that closed convex set cannot exceed its distance to the original predictions. This guarantee concerns the sum over the primary horizons. It does not ensure calibration, protect the early score or resolve a change in the underlying process.

## Reproduce

Run from the research checkout with the pinned environment.

```sh
python -I -B benchmarks/new_modeling/calendar_pool_example.py
python -B -m pytest -q tests/test_calendar_pool_example.py
```

The command accepts no file or data options. It reports the generated primary and eight-hour results. The [tests](../../tests/test_calendar_pool_example.py) verify the earlier service-gate implication on invented groups, compare the projection with an independent isotonic solver over 625 input vectors, check the objective gradient by numerical differentiation, and exercise publication, censoring, clock changes, hand-offs, an unseen service and the three fixed scenarios. The auxiliary prediction is fitted separately. Changing only early labels leaves the primary forecasts unchanged.

Retain the current release and its restrictions. A real comparison would need independently eligible evidence, an explicit observation policy and group checks that can be completed. Nothing here changes the winter study or justifies a public eight-hour answer.
