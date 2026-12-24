# Monitoring a filing forecast

The operational question is whether the bundle in service at filing predicted a qualifying **recorded closure**. Acknowledgments can count. A transfer does not. This check does not measure repairs, visitor satisfaction or the accuracy of the experimental already-open screen.

## Use two clocks

The live snapshot's `data_end` is the newest **included** event in Boston time, capped by retrieval. The separate `observed_at_utc` is when the job could first see the record. The scheduled training and feature cutoffs remain exclusive. Elapsed follow-up, recency windows and receipt delay are measured in UTC, including across clock changes.

For an invented example, suppose the newest event is at 08:30 Boston time and the job receives the file at 11:30. A closure at 08:20 appearing for the first time in that file can be scored at 11:30 if the whole horizon has matured. Reconstructing the 08:30 information set without the later receipt must withhold it. The label join defaults conservatively to the event clock when the observation clock is omitted.

[Scoring](../../b311/ops/scoring.py) preserves the first observed closure after a later reopening or rewrite. It withholds labels when the registry is absent, a key is unmatched or ambiguous, the record disappeared, a timestamp or closure category is inconsistent, or an opening, exit or receipt lies beyond its relevant bound. An observable record with no closure gives a negative only after the full horizon. Missingness may be related to the outcome. Withholding a label prevents an invented negative and does not eliminate selection bias.

The forecast log can contain cases still open when first seen and cases already closed then. The two groups are selected partly by speed of closure. Monitor their combined result when both use the real filing-time bundle. Replays stay separate. Duplicate live forecasts cannot supply extra evidence. The secondary conditional check includes transfers already recorded at first sight, since it conditions on no qualifying closure. The resident's question conditions on still being open and needs both causes of exit.

## Read the evidence

| Check | Observation window and interpretation |
| --- | --- |
| Primary Brier | Requests opened from 35 days before the latest event up to, but excluding, seven days before it. Average the 1-, 3- and 7-day squared errors on the same answered requests. |
| Calibration | A positive mean gap means overstatement. Ten-band expected calibration error measures average absolute within-band disagreement. Opposite errors can cancel in the signed gap. |
| Most recent mature week | Compare the seven-day gap for openings 14 to 7 days ago with the week before. Each week needs 1,000 scored requests for the change. The latest week's absolute gap over 0.08 with at least 1,000 scored requests calls for review of rollback. |
| Broader warning | The existing 0.05 calibration warning uses the largest absolute mean gap across the three primary horizons over the 28-day window. Service checks use the seven-day gap and the existing 200-request, 0.10 rule. |
| Drift | Compare the most recent seven elapsed days with the preceding 28. Forecast PSI uses ten probability bins. The existing alert needs at least 500 forecasts in each period, 14 reference dates and PSI over 0.25. |
| Service mix | Total variation is half the sum of absolute changes in service shares. It ranges from zero for an unchanged mix to one for disjoint mixes. Within-service movement compares average forecasts with at least 11 observations per service in both periods. Weights are the smaller of each service's two forecast shares. Shared mass measures how much overlap supports that comparison. Neither diagnostic proves a cause. |
| Availability | Coverage is the share of logged requests receiving estimates. The existing warning needs at least 500 requests and coverage below 80%. It cannot detect filings missing entirely from the feed. |
| Freshness | Data age measures the feed. Model age uses the tree fit date when available. Refreshing counts cannot make a tree fit younger. Missing fit dates remain unknown. |

Zero or insufficient evidence is shown as unavailable. It never implies perfect calibration or a successful recovery. For normal daily updates, pass the assessed rules to [alert reconciliation](../../b311/ops/quality.py). If a rate cannot be measured, the last alarm can stay open until fresh evidence is available. The absence of a new category or a job failure is handled as an event. Alerts do not authorize promotion, rollback or a change to the release floor.

## Keep the disclosure boundary intact

Use [the projection functions](../../b311/ops/disclosure.py) before storing or rendering monitoring data, including old snapshots, dashboard responses, history, CLI output and weekly Markdown. The full precision calculations are private inputs. A projected object can be projected again after JSON serialization. A marker claiming that it was already redacted has no special authority.

- `safe_monitoring(summary)` retains validated operational timestamps, bundle references, source age, model age, readiness flags and fixed evidence bands. It drops raw counters, reasons, errors, jobs, service names and overlapping week, kind and service tables.
- `safe_weekly_report(report)` applies the same quality gate. The primary panel requires at least 1,000 verified supported cases, no pending primary answers and identical cohort sizes. It checks the counts closed by day 1, from days 1 to 3, from days 3 to 7 and still unclosed at day 7. A nonzero group under 11, a small complement or missing evidence withholds the panel. Brier is displayed in hundredth-wide bands. Gap and calibration bands are descriptive.
- `safe_alert(alert)` keeps only recognized rules, their locally defined guidance and validated operational times or run references. User-supplied details, measurements and counts do not enter alert history, notifications or the outbox.
- Delay percentiles need enough observations on both sides. External delay bands require 1,000 observations. A 95th-percentile latency band needs at least 220 requests, distinct from the internal operational threshold. API error-rate bands require safe numerators and complements.

A blank or withheld breakdown is intentional. Do not recover it by subtracting another total or send the private object to a log for diagnosis. The projection reduces disclosure risk through suppression and coarse categories. It provides no formal privacy guarantee across external sources.

## Verification

[Monitoring checks](../../tests/test_monitoring_safety.py) and [conditional checks](../../tests/test_conditional_check.py) use invented records. They exercise missing keys, disappearing cases, chronology, delayed ingestion, daylight saving, hand-offs, repeated forecasts, calibration cancellation, changing service mix, empty windows, alert persistence and re-projection of malformed historical summaries. No live data or alert delivery is needed. This evidence establishes local behavior only.
