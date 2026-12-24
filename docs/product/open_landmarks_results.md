# O1. How well did the weekly answer describe the next seven days?

**Keep the already-open method experimental.** The two most common phrases for waits of 7 or 14 days had observed rates consistent with their ordinary meaning. The current evidence does not establish every phrase, every service or the accuracy of the headline comparing a wait with the usual one. There is no basis here for a new pause rule or a broader release.

## A different question from the earlier wording study

The earlier study [checked the observed rate with the same wording function](../../benchmarks/request_signals/open_wording.py) that caps a forecast by age. For a request open more than three days, even a hypothetical 80% observed rate would turn into “About 3 in 10.” That test cannot detect an understatement at the ceiling.

O1 took the actual words returned by [the daily method](../../benchmarks/request_signals/open_method.py) and compared them with **uncapped** observed frequencies. “About 3 in 10” requires at least 25% and less than 35%. “Very few” requires under 5%. Each filing received one assigned wait before its status was considered. The original method determined support and counted its ratios anew each morning. The [previous parity check](../../benchmarks/request_signals/open_method_check.py) supplied a service list and the earlier study's fortnightly ratios to isolate implementation agreement.

## What a resident would have seen

The replay allocated 48,416 development filings to one wait each. Of the 10,916 requests still open at that wait, 6,919 (63.4%) received a weekly sentence. These are designed proportions. Longer waits were deliberately sampled more heavily and the actual mix of visitors is unknown.

| Elapsed wait | Still open | Unsupported or held | Unusual wait | Too little history | Received a weekly sentence |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 hours | 3,862 | 639 | 54 | 91 | 3,078 (79.7%) |
| 2 days | 1,820 | 484 | 301 | 13 | 1,022 (56.2%) |
| 7 or 14 days | 5,234 | 1,248 | 1,053 | 114 | 2,819 (53.9%) |

These [screen counts](../../reports/open_landmarks/coverage.csv) include every case still open at the assigned time. The comparison-only screens cover unusual waits, too few earlier requests of this age or a service still new to the system. Illegal Graffiti stayed withheld.

Only the following [weekly phrases](../../reports/open_landmarks/sentences.csv) met both the reporting safeguards and the evidence floor of 500 requests across at least eight filing weeks. The template continues with “similar requests that were still open this long were closed within the next week.”

| Wait | Phrase | Requests | Closed within a week | Weekly block interval | Entire interval within band? |
| --- | --- | ---: | ---: | --- | --- |
| 12 hours | About 9 in 10 | 1,553 | 88.9% | 84.9% to 92.3% | No |
| 7 or 14 days | Very few | 1,041 | 1.8% | 1.1% to 2.6% | Yes |
| 7 or 14 days | About 1 in 10 | 1,200 | 11.7% | 9.9% to 13.7% | Yes |

The 12-hour point estimate fits the band, but the interval crosses its 85% lower edge. No claim follows for the other phrasings, including the three-in-ten ceiling. Agreement for pooled groups also cannot establish the same reliability within each service.

## What rounding and abstention cost

The [primary comparison](../../reports/open_landmarks/loss.csv) covers the same 2,819 long-wait requests receiving a weekly sentence. Brier loss was 0.081360 on the model probability and 0.081951 on the displayed frequency. The paired increase was **0.000592** (95% interval 0.000235 to 0.000990), about 0.73% relative. All changes were computed before rounding the table. For this scoring exercise “Very few” is represented by the midpoint 0.025. That midpoint is an assumption about interpretation, never a probability shown to residents. The result combines rounding, the age ceiling and the midpoint convention.

For those long waits the displayed frequency exceeded the observed share by 0.45 percentage points on average (−0.56 to +1.52). The underlying estimate was 0.18 points low. For the 1,053 unusually long waits where a sentence was withheld, the [undisplayed probability](../../reports/open_landmarks/unusual.csv) was 2.80 points high on average (−0.32 to +4.57). This difference is uncertain. The unusual-wait screen should keep its explanation and official tracking action. These figures cannot justify filling in its missing number.

The extra pause comparison, the long-wait uncapped rounding diagnostic and the headline agreement details were withheld by the joint reporting safeguards. No verdict is available for those comparisons. All permitted headline, sentence and abstention paths in the replay matched the contract fields, including the next action. Whether residents understand the answer still needs user testing.

## Reproduction and limits

- The [pre-analysis plan](open_landmarks_plan.md) was frozen at `e6c5557`. The study implementation at `e57db73` used the unchanged 0.4.2 contract from `f44cf1a` and the verified projection from `af053fa`. [Provenance](../../reports/open_landmarks/provenance.csv) records the input and code fingerprints, settings and 98.4 seconds of computation on the local machine.
- Filing weeks ran from 3 August through 1 November 2026. Every assigned landmark allowed seven full days of follow-up before the development boundary. Questions used elapsed UTC time. Each daily method saw filings and exits strictly before the latest 08:30 Boston cutoff assumed available at noon. The resident was assumed to know that the case was open at the assigned moment. No ticket lookup was performed.
- The target is recorded closure of this case excluding hand-offs. Closures marked Noted count even without field work. The replay reconstructs status from a later export. Earlier reopenings, disappearances, changes of service, missing cases and actual publication delays remain uncertain. The method and wording had already been selected on this history.
- Intervals resample thirteen whole Monday filing weeks in 4,000 paired draws. Closures within a week can share operational shocks with the next week. The secondary intervals are exploratory. These weekly Brier values concern one seven-day answer on a different population from the earlier repeated-moment average across three horizons.
- [Disclosure checks](../../benchmarks/open_landmarks/reporting.py) classify every field and track intersections of published cohorts, including binary answers. A proposed split is withheld if it could leave a nonzero group below 11. No individual predictions, daily curves or resident references are saved.

From this worktree with the pinned environment and verified development cache, the following commands check the study and create an ignored local aggregate run. The runner refuses to overwrite an existing output.

```powershell
python -B -m pytest -q tests/test_open_landmarks_data.py tests/test_open_landmarks_replay.py tests/test_open_landmarks_reporting.py tests/test_open_landmarks_reports.py tests/test_request_signals_open_method.py tests/test_request_signals_open_wording.py
python -B -m benchmarks.open_landmarks.run --development
```
