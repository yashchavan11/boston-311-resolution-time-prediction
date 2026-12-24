# M5. How much is an optional neighborhood worth?

**Keep neighborhood optional.** It helped the eight-hour estimate in all eight historical windows. The five-minute clock model still helped without it. For the main one-, three- and seven-day question a simple method did better than the exposure model with either set of inputs. There is no change to the service or the release decision.

## Same requests at the five-minute serving clock

These are development replays, with monthly and seasonal conditions shared across the methods. We used 50,328 initially supported requests mature at eight hours and 45,827 initially supported requests mature through seven days. Each row compares identical requests and refresh schedules. Lower Brier scores mean smaller squared probability errors. Positive reductions favor the exposure model.

| Question | Neighborhood | Exposure model | Best simple | Refit incumbent | Reduction vs simple | Reduction vs incumbent |
|---|---|---:|---:|---:|---:|---:|
| 8 hours | Given | 0.148655 | 0.152340 | 0.160629 | 2.42% | 7.45% |
| 8 hours | Omitted | 0.151539 | 0.154634 | 0.162731 | 2.00% | 6.88% |
| Mean at 1, 3 and 7 days | Given | 0.115916 | 0.114918 | 0.114959 | −0.87% | −0.83% |
| Mean at 1, 3 and 7 days | Omitted | 0.116765 | 0.115602 | 0.115791 | −1.01% | −0.84% |

The added control counts filings by service and kind of day and gives more weight to times close to the time of interest. It uses a triangular kernel with a fixed 90-minute radius. When the neighborhood is given, one version adds the neighborhood difference on the log-odds scale. For instance, if the neighborhood has historically doubled the odds of closure, that correction doubles the odds at the relevant time rather than adding the same percentage to every case. The fixed plan also tests a version with pooled local cells. All four horizon probabilities are projected to be nondecreasing.

The odds adjustment won both comparisons among the simple methods when neighborhood was given. Without it, the smooth curve won at eight hours and the day-type and time-of-day curve won on the primary score. The best method was identified separately in each development comparison. These are estimated benchmarks. The intervals below condition on that selection.

## Why this changes the earlier conclusion

In [M4](time_exposure_results.md) the best available simple eight-hour comparison was 0.156169. The exposure model beat it by 4.82%. The new smooth odds control reduces that lead to 2.42%. Rounding the filing time down to five minutes makes little difference to the exposure score. The stronger control explains much of the change. At the primary horizons the new simple control even edges out the refitted incumbent by 0.000041 on initially supported requests. There is no paired evidence here that such a small difference will generalize.

At eight hours the exposure model beat the strongest simple comparator in six of eight folds with and without neighborhood, and beat the matched incumbent in all eight. With neighborhood the absolute improvement over the simple method was 0.003685, with a paired 95% weekly interval of 0.001758–0.005667. The relative interval was 1.17–3.70%. Without neighborhood the absolute improvement was 0.003095 with interval 0.001095–0.005066, or 0.71–3.25% relative. Grouping into fortnightly blocks kept both intervals favorable, with only eight such blocks.

With the service’s verbal frequency ranges scored at their midpoints, the eight-hour losses were 0.149375 versus 0.153100 for the strongest simple model and 0.161498 for the refit with a neighborhood. Without it the three figures were 0.152238, 0.155399 and 0.163678. The equivalent probability for “very few” is set to 2.5%, and for “almost all” to 97.5%. These choices are scoring conventions. This prospective feature is absent from the current resident page.

Mean eight-hour probability was about 1.02 points too low with area and 1.14 points too low without it. Ten-band calibration error was 1.83 and 2.03 points, respectively. Corresponding simple-model errors were 2.25 and 2.43 points, even though their overall averages were closer. Opposite errors in different probability bands can cancel in the overall average.

## The extra question

The same exposure method scored 0.002884 better with a recorded neighborhood than with the field omitted. The reduction was 1.90% with a 95% weekly interval of 1.41–2.45%. Both uncertainty calculations and all folds favored the field. The gain after converting to phrases was 0.002862. This meets the [fixed optional-input screen](optional_area_plan.md). The matched incumbent’s corresponding reduction was 1.29%. The exposure model’s primary reduction from having the area was 0.73%.

If a random half of residents correctly supplied a neighborhood, the expected improvement over always omitting it would be about 0.001442, or 0.95% at eight hours. This illustration assumes uptake independent of request difficulty. Real visitors might select a different neighborhood, or only answer in unusually complicated cases. The recorded area is an optimistic stand-in. A request with an omitted location uses the service parent in the exposure model and the unknown category in the incumbent. Neither the default nor the voluntary path needs a street address.

## Broader eligibility and limits

Among all 62,902 eight-hour-mature requests, the exposure model beat the simple method by 1.69% with a neighborhood and 1.28% without it. The latter weekly interval ranged from 0.15% worse to 2.81% better. The default path is less convincing for the broader population. On all 57,721 seven-day-mature requests, the incumbent scored 0.113757 with area and 0.114364 without it, better than both alternatives. This is a reason to retain it for the core question. Neither development population represents actual visitors or the exact restricted release.

The historical replay required 975 seconds locally, of which 924 seconds were eight matched refits shared across both input paths. It reproduced the original exposure and counting controls and matched the M3 tree scores within the registered tolerance. The outcomes use elapsed hours from the original filing, even when the prediction inputs use the preceding five-minute boundary. The same publication clock was applied to all competing methods. This estimate of availability cannot identify unrecorded delays or later edits.

The plan at `a3e6ce2` and implementation at `2370fc0` preceded the full replay. The evaluation uses repeated development periods, all before Nov 23. No primary comparison here met the 5% ambition. The tests are exploratory, with few independent time blocks and multiple comparisons. No new feature, probability or wording qualifies for release from this evidence alone.

[Scores](../../reports/optional_area/scores.csv) · [Paired differences](../../reports/optional_area/paired.csv) · [Calibration](../../reports/optional_area/calibration.csv) · [Decision](../../reports/optional_area/decision.csv) · [Provenance](../../reports/optional_area/provenance.csv) · [Arithmetic checks](../../tests/test_optional_area_reports.py)
