# L1. Rehearse a movement comparison on invented requests

**A synthetic design check only, fixed before running.** This work is separate from the registered winter protocol and the earlier lifecycle design. It does not schedule an evaluation, unlock records, extend retention or revise an eligibility threshold. There are no file inputs, credentials, copied rows or service calls. Use [the outcome-blind reader](lifecycle_safety.md) only for changes. Generate every action and exit in memory. Release only categorical diagnostic results.

## Decision and observable history

A resident whose request was still open at a known status time might ask whether an observed team change affects the chance of the City recording a qualifying closure within the next seven days. This exercise tests whether the procedure could detect an effect under controlled conditions, keep an unknown status uncertain and avoid inventing an effect from different kinds of requests. It cannot determine an individual case's progress or show that a move caused a delay.

Assign one landmark per invented request before drawing exits. Use 20 Monday status cohorts of 2,000 invented openings each, starting January 8, 2024 at 08:30 Boston time. The first 12 weeks seed the comparisons and the last eight are evaluated in order. Each filing is either 14 or 21 elapsed days old at its status landmark. The observation through time T is published later and received three hours after T. Receipt determines what can be used. The seven-day forecast starts at the time T when the request was known open.

Generate daily observations from eight Boston calendar days before T through T. A change lies between the last observed nonblank team and the next observed nonblank team. Mark a move in the last 168 elapsed hours only if the entire interval fits in that window and is shorter than a week. A later ambiguous observation cannot erase an already established change. With no qualifying move, missing history, a change straddling the boundary, a gap of at least a week, an absent copy of the request or a blank team can make the feature unknown. A request missing from the latest status is not known open. Without this evidence, say only that there was no *observed* change. A switch and return between exports can be invisible.

The outcome is the first qualifying closure in (T, T + 168 elapsed hours], with competing hand-offs kept as misses. A prior exit at or before T precludes the landmark. A confirmed later exit does not make a case a success at seven days. A vanished record or missing follow-up remains unresolved. The available verification time is the full horizon plus six hours and an independent delay of up to a day. Train only on earlier, complete and already observed outcomes before the current receipt. No early inclusion of quick closures. No repeated cases or retroactive imputations.

## Fixed simulations

Use deterministic independent random streams for service and age, assignment, observation gaps, outcome, availability, the shuffled comparison and resampling. The root seed is 20261224. Reuse the design across these fixed scenarios.

- **Null with confounding.** Let s and a be binary service and older-age indicators with equal probabilities, and w the parity of the status week. The move probability is 0.08 + 0.32s + 0.04a + 0.04w. The closure probability is 0.10 + 0.20s + 0.04a + 0.02w regardless of movement. A raw association can exist even though a team transition adds no information given these fields.
- **Weak.** Move probability 0.20, closure probability 0.16 without a move and 0.21 with one.
- **Strong.** Move probability 0.20, closure probability 0.16 without a move and 0.36 with one.

The simulated rates are conditional on remaining open at T. A known move changes the assignment during the last week. Independent blank assignment observations affect approximately 5% of cases and unresolved follow-up about 0.5%. Also permute known movement within service, age and week, leaving unknowns in place and keeping outcomes fixed. Fit the same procedure on the permuted histories.

## Comparison, controls and stopping

The reference is a simple empirical frequency among earlier mature cases of the same service, age and week parity, using half a success and half a failure of smoothing. For each observed movement state, add 50 observations at that reference rate. Use the unchanged reference for unknown movement. This controlled reference is a test instrument. It cannot replace the reviewed already-open method required for any future real comparison.

Compare predictions on the same opportunities overall, on observed moves and on the rest, retaining every missing follow-up. Bound the paired loss difference at both possible binary outcomes. For a required fractional reduction r, take the larger of the two possible values of candidate loss minus (1−r) times reference loss for each unknown outcome. Average those worst cases together with all observed differences. The comparison cannot benefit from deleting the hard cases.

Require a reduction of at least 2% overall or at least 5% on observed changes with no harm to the rest. In the corresponding panels require the upper 97.5th percentile of the ordinary paired loss difference to be below zero. Use 4,000 resamples of entire landmark weeks and repeat with adjacent fortnight blocks. Recompute the denominator with each draw. There are only eight weeks and four fortnights. Treat the exercise as a software test and evaluate sensitivity to those blocks. Do not claim significance for a real population.

**Kill the implementation** on future-information dependence, duplicate membership, advancement under the null or weak scenario, advancement after shuffling, or failure to recognize the strong scenario. Do not adjust the assumptions after viewing results. A pass establishes controlled behavior only. The caller must not substitute one-landmark results for the original all-open-moments design. A future design needs agreement with the request-signals study, grouped uncertainty for repeated requests, the actual conditional comparator, sufficient verified coverage and its own independent authorization and review.

For orientation, with 20% movers and perfect information, the extra resolution from the strong signal is 0.2 × 0.8 × (0.36 − 0.16)² = 0.0064. The marginal rate is 0.20, so the oracle reduction is 4% against 0.16 Brier loss. In the weak scenario the analogous reduction is only about 0.28%. Detectability of a rate difference cannot replace a paired-loss power analysis.
