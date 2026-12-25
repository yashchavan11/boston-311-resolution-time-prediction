# D4. Coverage lost to the public beta's additional service check

**Disclosure feasibility plan, 25 December 2026.** The sole question is how many percentage points of potential numerical coverage the extra service check can remove. Freeze this plan before implementation. No historical calculation is authorized by this document.

## What changes

Pin the research definitions at `8abc128ecf4c57d821e0e81afb48f0b07be2f9c2` and the integration code at `fd75c54496d93915de074a0cff7d46680432a382`. Use `b311/ops/beta_pages.py` (`eligible`, `render`), `b311/release.py` (`service_options`, `apply_policy`), `b311/features.py` and the reviewed filing list and renderer. Require agreement on the relevant source, thresholds, restrictions and allowlist. Stop on any mismatch.

Use the original eight fortnightly opening windows, 3 August 2026 00:00 inclusive to 23 November 2026 00:00 exclusive in Boston. Count each filing once. The denominator $N$ is the already published 57,721 openings whose actual UTC opening plus 168 elapsed hours falls strictly before the exclusive end. Verify the existing initial-support total of 45,827. Never select on an early exit.

Conceal neighborhood for every query. Use the beginning of its five-minute Boston step. The assumed available cutoff $c$ is 08:30 of the same Boston date from noon onward, otherwise 08:30 of the previous date. Flooring cannot cross noon. For service $s$ and $h$ in 1, 3, 7 and 30 days, let $n_h$ count openings of $s$ in the Boston wall-clock interval

$$
[c-(56+h)\ \mathrm{days},\ c-h\ \mathrm{days}).
$$

For the first three horizons only, $k_h$ counts qualifying closures among those openings, recorded strictly before $c$ and within $24 \times h$ elapsed hours of opening. Use the checked as-of clock, including DST. A hand-off stays in $n_h$ and contributes zero to $k_h$. Only opening counts are needed at 30 days for D4. The prior development loader retains its original alignment checks.

Initial support requires $n_1,n_3,n_7\ge100$ and $n_{30}\ge30$. Let $A_i$ denote an ordinary numerical answer under that support, the fixed service restriction, the five-duration and 17-frequency list, valid forecasts and checked primary horizons. A missing or unchecked median falls back to a frequency. The week is available even when no earlier deadline reaches 65%. This is why the presence of a number is invariant to the forecast curve under these assumptions. It says nothing about the type or accuracy of the words.

Set $G_i=1$ exactly when $\min(k_h,n_h-k_h)\ge11$ for **every** primary horizon. Otherwise set $G_i=0$. The estimand is the increase in abstention in percentage points across all mature filings.

$$
100W/N,\qquad W=\sum_i A_i(1-G_i).
$$

This is service eligibility under a fresh, functioning schedule. Hold publication availability fixed in both policies. The live 36-hour expiry, actual catalog times, whole-grid refusals, repeated local hour, deployment gaps, inaccessible options and visitor mix are outside the estimand. No answer-level improvement, neighborhood effect, service accuracy or actual exposure is measured.

## Fixed protection method

Use the full [D2 protection design](display_replay_d2_plan.md). The nine M1 fields suffice for the service check but cannot establish the earlier protected duration and phrase memberships. A bound from a coarser partition could treat almost every opportunity as uncertain. The approved development-only protection replay therefore takes precedence. **If it cannot be verified, stop.** There is no alternative calculation after inspecting the data.

Use only the pinned, clock-verified nine-column M1 opening projection for the new guard. The one additional input for disclosure protection is the existing D1 **development** cache through the reviewed [loader](../../benchmarks/resident_display/replay.py). Require its original file digest, allowlisted four estimators, model/fold/row-position/curve projection, exact alignment and component identity. Do not expand its fields, load any reserved forecast or attach case identifiers. Reuse only the original incumbent for D1/D2 protection. No new predictions, training, actual service calls, new sources, D3 analysis or hidden estimate reconstruction.

1. Verify the prior pinned UI source for the protection replay. Confirm that the integration's ordinary numerical eligibility matches its service membership, support, policy and checked deadlines. Reproduce the existing public D1 checks and D2 band and certificate payloads exactly, in memory. Use no intermediate counts to estimate a suppressed result.
2. Reuse [prior and classify](../../benchmarks/resident_display/bounds.py), including earlier maturity, support and fortnight memberships, the published recent six-service split, the released service-duration and literal under-hour memberships, the four released frequency phrases and all associated released outcome splits. Retain every sealed parent intact. For previously resolved duration blocks, preserve the exact D2 follow-up and outcome split order through the terminal children, including unscored children. Keep the five-service duration branch and the mechanical-only duration branch distinct. The existing duration generator yields sizes, so a reviewed traversal must retain the matching row sets in memory and verify equivalence on synthetic examples and the original public bands.
3. Outside the mature initially supported population, or where prior definitions prove a number impossible, assign no additional abstention. On a sealed or otherwise unresolved parent that could receive a number, assign its entire mass to uncertainty. Never ask which of those members would pass. On each remaining resolved numerical leaf, allow exactly one split on the combined three-deadline guard. Retain constant leaves. If either nonempty child is below 11, seal the entire leaf without recording its split. Do not inspect, count or publish individual rejection reasons.
4. Let $L$ be the mass guaranteed to lose a number, $R$ the mass guaranteed to retain one and $U$ the entire uncertain mass. Use $L\le W\le H=L+U$. Require $L+R\ge200$, $L\ge11$ and $R\ge11$. None of these quantities is a report field.

## One possible disclosure

Report only one outward **five-percentage-point grid band** for the additional abstention on the all-mature denominator. With integer arithmetic, use

$$
\ell=5\left\lfloor\frac{100L-1}{5N}\right\rfloor,\qquad
u=5\left(\left\lfloor\frac{100H}{5N}\right\rfloor+1\right).
$$

Require $0\le\ell<u\le100$ and total width at most ten points. Even an exact tie widens the bound. These are deterministic disclosure bounds. Never give another precision, an additional coverage rate, a second denominator, a complementary number or any group, service, reason, calendar or fold detail. The [existing D2 no-number band](display_replay_d2_results.md) remains unchanged. No sampling interval or real-world uptime claim follows.

Before release extend the [D2 public integer certificate](../../benchmarks/resident_display/certificate.py) with the original constraints unchanged. The ordinary numerical mass is $A=d+x+f$ in its existing notation. Add $L,H,R,W$ and enforce $L\le W\le H$, $R\le A-W$, $H+R\le N_{\mathrm{initial}}$, the evidence floors and nonnegative complements. Encode **both inverse rounding constraints** $\ell N<100L\le(\ell+5)N$ and $(u-5)N\le100H<uN$. Include every applicable earlier duration, phrase, cohort and other released overlap, its residual and the consequences of either a release or a withholding decision. For each earlier numerical subset with mass $C$, account for the possible losses inside it and in $A-C$ simultaneously. A solver may construct hypothetical compatible counts. It may never recover actual hidden membership or counts.

Require an independent exact-integer check of a joint radius-11 interior box for the nonconstant recoverable quantities, preservation of the earlier public bounds and protection against differencing or isolating a nonzero group below 11. Check prior outcome descendants and any newly implied residuals separately. A passing old certificate alone or a continuous relaxation is insufficient. If a necessary proof, overlap protection, useful width or agreement check fails, withhold the whole result without disclosing the cause.

## Verification and integrity

Use invented cases first. Test both support edges, numerator and complement at 10 and 11, hand-offs, exact cutoff exclusions, noon, both clock changes, missing and pending medians, and a changed weekly check that invalidates the coverage premise. Compare as-of service statistics with the frozen integration implementation. Verify the bound on invented fully enumerated partitions, tiny children, quantization ties, inverse constraints and incompatible prior releases. Test that sealed rows never reach the new split. Freeze and review the implementation separately before a single authorized attempt. Require exclusive start and completion records, immutable prior reports, fixed output fields and generic diagnostics. Keep all case work in memory. No alternative population, different grid, relaxed proof or retry after failure.
