# D2. How often a resident would see a time, a frequency or no number

**In the last four development weeks, among requests supported after the service restriction, the five-service policy gave a duration to 22–24%, a frequency to 68–70%, and no number to 7–8%.** The earlier approximate 24%, 69% and 8% figures fall inside these bands. The exact five-service counts remain withheld.

These percentages are deterministic disclosure bounds. They include uncertainty deliberately added to protect small overlapping groups. They do not measure sampling uncertainty or future forecast quality. The ranges need not add to 100% at either endpoint.

## How the denominator changes the answer

| Development population | Typical duration | Frequency | No number |
|---|---:|---:|---:|
| All seven-day-mature requests | 18–20% | 52–57% | 26–31% |
| Mature requests meeting initial support | 23–25% | 66–71% | 7–12% |
| Mature requests after withholding Illegal Graffiti | 23–27% | 66–74% | 6–9% |
| Last 28 days after the restriction, including immature requests | 22–24% | 68–70% | 7–8% |

The last row reconciles the earlier coverage claim. The first row is the closest of these to how often the overall mix of development filings would get a useful number. It includes requests from services with too little history. Neither row measures website visitors. The replay used the recorded neighborhood and filing time. It cannot establish the performance of the default citywide request or the five-minute serving clock.

The six-service rule gave a duration to 28.0% and a frequency to 64.3% in the recent population, using the [already released coverage table](../../reports/resident_display/coverage.csv). The policy change moves Illegal Dumping or Disposal from durations to frequencies without changing which requests get a number. [All coverage bands](../../reports/resident_display/d2/coverage.csv) use the same policy identities across populations.

## Does the displayed time help?

Each request here received a duration and could be observed through three times the rounded value D. A hand-off or a still-open case counts as no closure by the deadline. For “under an hour,” the numerical limit D is one hour. Recorded closure can occur without a repair.

| Measure | Five services | Six services | Descriptive criterion |
|---|---:|---:|---:|
| Closed by D | 48–56% | 48–54% | 40–60% |
| Closed after half D and by twice D | 52–60% | 52–60% | At least 50% |
| No closure by three times D | 12–20% | 12–20% | At most 20% |

Both sets meet all three reference levels after accounting for the width of the [released bands](../../reports/resident_display/d2/duration.csv). This is a pooled result in a window used for development. The two policies show durations to different groups. These results do not establish a gain from choosing five services over six. They also leave a substantial risk of overpromising. In [D1’s literal wording check](display_replay_results.md), only 49.0% of “under an hour” examples actually closed before one hour.

## How we protected small groups

The [plan](display_replay_d2_plan.md) was committed at `ecb4ef2`, and the [implementation](../../benchmarks/resident_display/d2.py) at `6267da5`, before the D2 run. It reuses D1’s fixed inputs and display rules. It starts from groups formed by already public time windows, eligibility and D1 outcomes. When a new split would leave a small cell, the whole affected block is left unresolved. The bounds let that block contribute anywhere from zero to its full size. Percentages round outward on fixed grids. The same uncertain quantities feed the comparison in every cohort.

A second check sees only the proposed bands and public constraints. It requires at least 23 consecutive integer choices in each independent dimension of a jointly feasible set. This protects against deriving a precise new count from the published cohort totals, transitions, complements and overlaps encoded in the check. It does not certify all possible outside information.

The [aggregate verification tests](../../tests/test_display_replay_reports.py) independently check the source and [payload hashes](../../reports/resident_display/d2/provenance.json), solve a separate integer feasibility problem and verify all 131,072 corners of a 17-dimensional box by direct arithmetic. These are hypothetical assignments consistent with the public bands. No hypothetical or actual hidden count is output. The test uses only published aggregate files and code.

```powershell
python -B -m pytest -p no:cacheprovider -q tests/test_display_replay_reports.py
```

For a source and synthetic check, use `python -B -m benchmarks.resident_display.d2 --ui-repo <checkout>` with a local Git checkout containing `6bf9cf7`. The development run requires the private approved inputs and a new output directory. It refuses to overwrite the existing result. D2 does not revisit D1’s withheld paired comparisons or add further phrase scores.
