# O2. The three-day wait comparison remains unresolved

**Keep the already-open comparison experimental.** The protected results cannot distinguish the reviewed service benchmark from a simple recent count. They also cannot establish that “usual”, “longer than usual” or “much longer than usual” represented the share of later requests still open after three days. This result is inconclusive. It supplies no evidence for changing the thresholds, presenting the labels on live tickets or approving either method.

## The distinction from the weekly estimate

At a status time, the headline describes how unusual it is for a request to remain open for this long. To test that claim requires a denominator of **all** later filings of the same types. Looking only at cases already known to be open at three days would put the observed fraction at 100% by definition. A qualifying closure or a hand-off at or before 72 elapsed hours ends the original wait. Neither establishes that work was completed.

The separate [O1 study](open_landmarks_results.md) asked about the next seven days given an open status at the start. Its narrower evidence for two weekly phrases cannot validate the three-day headline.

## What the comparison established

The [pre-analysis plan](open_headline_plan.md) at `5d63d6a` and [implementation](../../benchmarks/open_headline/run.py) at `af2a537` were fixed before the replay. Fourteen full Boston filing weeks ran from Aug 3 at noon to Nov 9 at noon, exclusive. All data are from development. No outcome of the reserved or winter window was inspected. Each service catalog was constructed at the assumed 08:30 data cutoff before the subsequent noon-to-noon filings. The comparison used 56 days of fully observed, same-service filings under identical support. Both methods kept the existing restriction.

The loss charges a wrong decision at each of the 20% and 50% thresholds, weighting mistakes so the break-even probability equals the threshold. Its largest value is 1.30. The primary contrast is reviewed loss minus simple loss on matched filings. Both the week and fortnight uncertainty envelopes span the full possible difference from −1.30 to 1.30. A coverage band of 62–83% for the reviewed comparison is also too wide for a precise claim. The four-day earlier catalog sensitivity resolved neither ranking. No apparent midpoint, ratio or direction should be interpreted as a point estimate.

## Why the published intervals are wide

Some of the same requests already contribute to public time windows, support groups and the earlier landmark report. A split that could disclose a small group makes a whole parent group unresolved. The calculation then considers every compatible contribution from that group, including the possible weeks of otherwise unassigned observations. Resampling intact weeks or fortnights propagates that ambiguity. The published intervals therefore reflect both sampling uncertainty and conservative disclosure control. Wide bands do not prove either bad model quality or unusually volatile service.

The [released intervals](../../reports/open_headline/bounds.csv) and [receipt](../../reports/open_headline/provenance.json) contain no case records. [Independent aggregate checks](../../tests/test_open_headline_reports.py) verify the source and result fingerprints, recompute the headline judgments and check joint integer feasibility. The next credible evidence would need a separate approved evaluation population with a disclosure design fixed before publication. Keep the existing winter protocol and all protected outputs unchanged.
