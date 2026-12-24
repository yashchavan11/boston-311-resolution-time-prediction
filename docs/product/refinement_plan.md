# D3. Would naming a neighborhood change a useful filing decision?

## Decision and design

The M5 result kept the question optional. Its eight-hour gain is for a question the page does not display. This study asks whether the existing optional choice has enough evidence to be emphasized in the **frequency** path. It makes no decision about the five duration services or a mandatory question. The product remains unchanged.

Fix the five-minute M5 serving approximation and the 17 frequency services in the UI at `4bf3293`. Let T be the earliest of one, three and seven days whose closure probability reaches 65%. If none reaches it, the page shows a week with a frequency below that threshold. The rendered day and words identify whether each of those three thresholds has been met. A sentence of “about 7 in 10” or more at a week is distinct from the lower-frequency fallback. Verify the renderer and threshold at both sides of every rounding tie. Do not mix this measure with Brier loss.

If A is the binary decision that a threshold has been met and Y is a qualifying recorded closure by that same deadline, the loss is

```text
[13 × A × (1 − Y) + 7 × (1 − A) × Y] / 20.
```

The two error costs are equal in expectation at probability 0.65. These are implications of the product's existing rule. No claim is made about residents' relative preferences. A hand-off is an exit without a qualifying closure. For each filing average the three losses. The primary contrast is default citywide loss minus optional-area loss. Positive favors the optional area. The estimand is improvement per filing across the fixed 45,827 initially supported, seven-day-mature requests. Both arms use the same eligibility and forecasts have to precede outcomes. A location cannot change this score on a restricted service, an unlisted service, a duration service, an unchanged statement or an unselectable location. Keep each such filing with zero incremental gain.

The optimistic alternative assumes everyone who can improve or change the visible line supplies the recorded neighborhood accurately. The citywide forecast remains when a neighborhood is missing, the unspecified placeholder or had no observation before the available publication. Any different headline from a selectable area establishes that the page could offer the choice. An unchanged line has zero decision effect irrespective of other possible choices. This cannot identify how often the prompt appears or how many people would use it.

## First stage, fixed resolution before spending time on fits

The candidate display threshold is worth further investigation if net decision loss falls by at least 0.001 per initially supported filing. That is one normalized unit of loss per thousand eligible filings. Require positive paired uncertainty bounds. Use a point-resolution tolerance of 0.002 total width so a material improvement and an equally large deterioration cannot both fit the same point band. This is an exploratory usefulness screen, separate from all release criteria. Precision comes before computation.

Reconstruct only the D1 prior memberships and D2 protected coverage blocks from their verified definitions. Follow the approved D1 projection and development cache pins, existing published controls and both UI versions’ shared rules. Never divide or recover a sealed D2 block. The number of such blocks and all their sizes, locations and actual contributions stay private. Treat every unresolved, potentially relevant filing as capable of contributing anywhere in [−0.65, +0.65]. Exclude from the uncertainty budget only filings outside the fixed denominator and blocks whose public definitions rule out the target path entirely. This is a conservative envelope by design. The width contributed before any new forecasts is 1.30 times the unresolved share.

**Stop before loading legacy inputs or refitting** if that contribution alone reaches 0.002. Report only whether the resolution check permits further work, with input and source provenance. Do not publish a residual count, estimated fraction, band, secondary breakdown, trial score, narrower partition or alternative tolerance. A stop establishes a limit of the disclosure design. It does not imply zero utility. Require at least 11 possible filings on either side of any count inequality implied by a released stop result. No negative result from this preflight changes a policy.

## Second stage, only if feasible

Freeze and test a separate implementation and release certificate before fitting. Use the original M1 new-system projection and M3 eligible legacy projection with the eight chronological M5 training cutoffs. Share one fit per fold across answers. Check the original M5 controls before masking missing and not-yet-selectable areas. Render the three checked horizons using the pinned page. M5 state age uses elapsed time, while the inherited UI used a Boston wall-clock difference at the fall transition. Label this an approximation. Do not read any individual evaluation forecast or any new-source column.

Propagate opaque contributions through paired weekly and fortnightly blocks before constructing outward-rounded aggregate bounds. Keep any unverified intersection unresolved. No exact counts, arm losses or per-service panels. All new contrasts must be protected against additive reconstruction with D1/D2 as well as the earlier horizon and fold constraints. Stop on any unresolved precision or joint disclosure failure. Do not reuse suppressed information or move to an easier cohort. Use invented rows to test gains, time boundaries, tie decisions, direction of loss, masked areas, mixed hidden groups, uncertainty, file checks and duplicate-run protection. No real-data result can change a release without a new independent evaluation.
