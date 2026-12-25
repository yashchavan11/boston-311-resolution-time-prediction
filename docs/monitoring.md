# Why a better overall score can warrant review

The [offline exercise](../benchmarks/monitor.py) invents two services and two filing periods. Both services get less accurate. The overall Brier score improves anyway. Run it from the project root with the Python standard library. It reads no data files, fits no model and makes no network calls.

```sh
python -I -B benchmarks/monitor.py
python -I -B benchmarks/monitor.py --verify
python -I -B -m unittest discover -s tests -p test_monitor.py
```

## Two clocks

The source must be less than 36 hours old. A missing, future or expired source gives `withhold_numbers` before scoring.

Outcome follow-up has a separate clock. The exclusive data cutoff must pass the full 168-hour deadline, even when a closure is already known. Scoring early successes first would exaggerate closure rates. The same mature, answered filings enter the 24-, 72- and 168-hour scores. Each target is one for a qualifying closure by its deadline. A handoff or a request still open at seven days has a target of zero at all three deadlines.

Coverage counts answers among **all** filings, including pending cases and abstentions in the denominator. It drops from 80% to 66.7%. In each period, 90.9% of answered filings have complete follow-up. Accuracy on that subset says nothing about errors on abstentions.

## Read the result

For each deadline, subtract the observed closure rate from the mean forecast. Service A overpredicts by 15 percentage points. B underpredicts by 5 points. B now accounts for three quarters of scored filings, up from half. The pooled gap is exactly zero at every deadline.

The Brier score averages squared probability errors equally across filings and deadlines. Lower is better.

| Comparison | Mean Brier |
| --- | ---: |
| Reference | 0.186250 |
| Current | 0.180208 |
| Current at reference service shares | 0.198750 |

First hold service shares fixed and change the losses, adding 0.012500. Then change the shares at current losses, subtracting 0.018542. The net change is −0.006042. This accounting depends on the order chosen and cannot establish causality.

The demonstration flags a coverage drop of at least five points, a service gap of at least ten points in either direction, or total variation of at least 0.10 in service shares. Total variation is half the sum of absolute share changes. These illustrative rules trigger human review only. They do not establish live thresholds or justify retraining.

The [tests](../tests/test_monitor.py) check missing services, maturity boundaries and a mix shift with unchanged accuracy. The whole metric panel is withheld for incomplete overlap, small nonzero cells or insufficient event counts or complements. These checks cover one disjoint invented panel. Repeated releases would need a separate disclosure review.
