# What a training-only signal can teach a filing model

## Status and purpose

This is an independent, local follow-up to the first simulator. That result motivated one change. The first teacher used a structured fallback whenever both channels were unavailable. Missing material can carry information, so that rule can change the average target the teacher passes to its student. Here the teacher uses what it learned about absent channels. Every student still receives the same public inputs. These simulations have no connection to the real evaluation.

Freeze this document and the settings file before making any new observations. Retain the parent study unchanged. Use its committed protocol, numeric settings and exact program fingerprint. No external files, labels, images, downloads, URLs, live code paths, uploads, model export or network access are permitted. Only artificial signals and aggregate reports may be used. No code is authorized to accept resident material.

## Data and chronology

Use the six original worlds, 24 artificial weeks with 64 filings per day, four chronological two-week test blocks and the original seven-day training embargo. Generate a fresh matched population for each fixed seed. The worlds share their context and underlying random draws within a seed. Every comparison is paired within a seed. One seed is one independent replicate. The light tests use seed 563 and the pilot uses 1133 and 1139. Confirmation uses the 48 integers from 1201 through 1248. Do not change, resample or drop seeds after viewing results.

Keep the original service, public time and load contexts, grouping, ridge strength, three-class interval hazards, daily count control, 50% count mixture and 50% mixing of soft and observed targets. The count control uses identical histories. The teacher observes only fully mature earlier labels and filing-time features. The public student can access no private input at inference. A missing or late cue is masked. All simulated users count in every comparison, including complete channel outages.

## The five students

- **Hard** uses the observed label for each at-risk interval.
- **Self** uses the original earlier structured model to soften the targets on teacher-eligible rows.
- **Fallback** uses the original full teacher with the original structured substitution when neither cue is available.
- **Availability** uses a teacher with structured inputs and presence indicators plus their interaction. Its conditional predictions for absent content are retained.
- **Content** uses the earlier full teacher and retains its own conditional probabilities for absent content.

Fit the teacher before each two-week teaching block, beginning at week 8, with the same prior and embargo as the first study. Store predictions only for that later block and only in memory. Use the teacher ledger for mature rows strictly preceding the student cutoff. Earlier rows without teachers retain hard targets. Fallback and Content share identical teacher coefficients. They can differ only when both channels are unavailable. The public student class, target weights and public query are identical across all four taught variants.

## Independent mathematical check

Calculate the exact ideal-teacher effect of the fallback at each of the 24 public contexts and three intervals in the selected world. Use the population law alone. Let R indicate that an interval is reached, X the public context, M the event that both channels are missing and p the class-probability vector. Replacing the true conditional probabilities on M with the public probabilities changes the expected softened training target, among teacher-eligible at-risk rows, by

    0.5 × P(M | X, R) × [p(· | X, R) − p(· | X, R, M)].

Condition on survival before the interval using products of preceding survival probabilities. Check the identity by summing over every latent state and every availability pattern. It must vanish for independent absence, for the null world and for total outage. Report the largest absolute closure-coordinate shift across cells and intervals. This quantity is a conditional training-target effect. It does not estimate the effect on Brier loss or on any real forecast. The probability law remains isolated from fitting.

## Endpoints and decisions

Primary loss is the mean filing-level Brier score at one, three and seven days. Compare Content minus Fallback, Availability, Self and Hard separately in the selected world. Negative favors Content. Use one paired mean per seed and two-sided 98.75% t intervals for each of the four comparisons. Bonferroni controls the family at 5% under the independent-seed t approximation. Reject a benefit claim whenever the upper limit includes zero. The correction is supported only against Fallback. Added content is supported only against Availability. A transfer claim additionally requires improvement over both Self and Hard. Report relative change against Hard and the original 5% ambition separately. Do not promote a model from a simulation.

Inspect the other five worlds, individual horizons and the conditional expected Brier difference as secondary diagnostics only. For expected loss average p(1−p)+(forecast−p)², where p is the exact public-context closure probability. The public predictors are independent of a current filing's latent state conditional on that context and their permitted history. This lowers evaluation noise and is never a training target.

## Required checks

- Match Hard, Self and Fallback to the first implementation on the same synthetic fixture.
- Verify the correction is restricted to jointly missing material, including when features arrive late. The public forecast receives no cue at the query. Altering either individual held-out channel or both together must leave all five predictions unchanged throughout that block.
- Preserve the training embargo and the issue time of every teacher prediction. Keep the same label mass on each interval and zero weight after exit. Never reuse a later teacher output for an earlier filing.
- Verify every test filing appears exactly once for every arm and predictions remain finite, monotone, and within bounds. Confirm the exact fallback calculation in null, independent, selected and outage conditions.
- No output contains individual rows, models or forecasts. A failed test or incomplete replicate set stops comparison.

This study has no language or photography benchmark. The parent’s geometric encoder uses known simulated area and intensity thresholds. It is a test of information use. In the shift experiment the synthetic writing style and lighting differ from training. No claim about Boston follows.
