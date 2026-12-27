# Content research protocol, version 1

Frozen before simulation or fitting. The companion settings file specifies every numerical design choice. The local SHA-256 commitment covers both files. A change requires a new version and a new set of confirmation seeds.

## Question and boundary

Can a model use information carried in two different channels at filing? Can any of the benefit transfer to a model whose only inference inputs are structured public context? The experiments here concern the behavior of a mathematical simulator. They cannot establish the value of real descriptions or photos, authorize their use, or measure the accuracy of any resident service.

Only an internal generator creates the inputs. An invented four-symbol message is a sequence of integers. A synthetic image is a small array of intensities. They have no linguistic or photographic source. No file, URL, camera, model download, external feature, timestamp from a real filing or person enters this study. Inputs, posteriors, fitted parameters and predictions stay in memory. Only seed-level aggregate evidence and summaries can leave a run. A fresh process runs on one CPU thread.

## Simulator

Each independent seed creates 24 artificial weeks starting on a Monday with 64 filings per day. Openings occur at five-minute steps. The public variables are one of three abstract services, an indicator of filing at or after 16:00, a weekend indicator and a public busy indicator given by the parity of floor(day / 3) plus floor(day / 11). This defines 24 possible contexts. The assigned service and step are sampled uniformly. There is no neighborhood input.

In each context two independent latent bits represent access difficulty and extent. Their Bernoulli means are the linear combinations in settings.py. These are the only common hidden causes of channel content and event hazards. Separate, deterministic random streams generate context, hidden state, channel absence, delays, semantics, style, nuisance detail, outcomes and shuffling. Arms within a seed see the same filings. Worlds share random draws within a seed. Only different seeds are independent.

The message carries a noisy access cue, a style cue and two independent filler symbols. A changed template can replace the usual semantic symbols with new ones. A figure is an 8 by 8 tile with a square patch at a random offset. Its width signals noisy extent. Background intensity encodes style. The learner must derive its features from visible tokens or pixels. It never receives the hidden bits, noise-free cue labels or renderer configuration as inputs. Late material is created but unavailable at filing, including during retrospective training. One quarter of unavailable channels arrive late. The remainder are absent. Both receive the same missing representation.

The generator creates the channels before drawing any outcomes. For intervals ending at 1, 3 and 7 days the possible outcomes are remaining open, recorded closure and competing transfer. A multinomial logit gives interval probabilities relative to survival. Closure logits use interval intercepts, service speed and additive late, weekend, load, signed access, signed extent and access-by-extent terms. Transfer logits use interval intercepts, service, late, signed access and signed extent. Signed bits take values −1 and +1. Coefficients are given in settings.py. A transfer ends risk and counts as zero for recorded closure. Filings still open at day seven are observed through the final deadline. Later outcomes are outside this experiment.

| World | Availability at opening | Information in the channels |
|---|---|---|
| null | Independent of the hidden bits | Both hidden effects on outcomes are zero |
| random | Independent of the hidden bits | The two semantic cues inform different hidden causes |
| selected | Depends on access for messages and extent for images | Same semantic relationship with selective availability |
| presence | Same as selected | Semantic and style cues are independent coins, so presence alone can help |
| shift | Same as selected | Style cues change from strongly aligned to strongly reversed at the first test week. Half the later messages switch to a new template |
| outage | Same as selected until testing, then both absent | Semantics stay unchanged, with no visible test channels |

Except in shift, style is independent noise. Tests will also alter one held-out channel at a time and remove every held-out channel. Synthetic tokens and geometric shapes demonstrate information transfer and failure modes. They do not test language comprehension, visual recognition or a particular foundation model.

## Forecast protocol

Four expanding outer fits each score a subsequent two-week block beginning at weeks 16, 18, 20 and 22, with week numbering starting at zero. At the start of day d a fitting row must have opening day strictly less than d − 7. This rule also applies to early exits. All test outcomes are generated through seven days of follow-up. The same complete filing population is used for every arm. The study simulates one reporting system and a fixed opportunity population without real release rules.

The count control uses the preceding 56 fully observed opening days, refreshed every day. At each deadline use the pooled rate, shrink service rates toward the pool by 20 filings and shrink service-by-slot rates toward their service by 50. Weekend, late weekday and earlier weekday are the three slots. All fitted arms use an equal-weight mean of this curve and a model curve. The count control stands alone. All horizons use the same eligible histories.

Fit an independent three-class ridge-regularized multinomial hazard model at each deadline on the cases then at risk, with survival as the reference class. Use the summed cross-entropy with a penalty of half the ridge strength times the squared coefficients. Public context is one-hot encoded over its fixed support. Presence flags include their product. The token features are binary word presence with a vocabulary learned from earlier visible messages in the fit. Pixel features are indicators of large occupied area and bright background extracted from visible tiles. Empty channel features are zero. Every design column is binary. Identical feature patterns can be grouped with exact summed target weights before numerical optimization. A fitting failure stops the run.

Convert interval hazards to cumulative incidence. Multiply each closure probability by the probability of still being at risk before the interval and sum these products in order. Verify both closure and transfer probabilities and monotonicity at all deadlines.

| Arm | Additional information at inference |
|---|---|
| count | Service, coarse filing clock and structured history |
| structure | Public context only, with hard training targets |
| flags | Both channel-presence flags |
| tokens | Flags and visible message features |
| pixels | Flags and visible pixel features |
| both | Flags and both feature sets |
| shuffled | The fitted both model applied after independently permuting each visible channel within public context, availability pattern and test block |
| student_structure | Public context only, trained with a structured teacher |
| student_both | Public context only, trained with a teacher that sees both channels |

Internal arms return the structured hazard exactly when both channels are unavailable. This conservative rule also applies to the teacher producing soft targets. The shuffled arm is a diagnostic for dependence on the content pairing. Student comparisons use identical public designs, sample membership, regularization, counting curves and target-mixing weights.

Beginning at week eight, every two-week block receives predictions from teachers fit only to fully mature earlier filings. Out-of-fold probabilities are conditional hazards before adding the count control. An outer student fit uses only fully mature rows. Before the first teacher is available it uses hard targets, and thereafter each observed period receives equal parts hard class indicator and the corresponding earlier teacher probability vector. This handles all three outcomes jointly. No student receives a test-time channel, presence mask, vocabulary, image representation, teacher prediction or private query. A student can benefit from finite-sample regularization. It cannot recover individual variation that is independent of public context.

## Oracle and checks

An evaluator alone enumerates the four possible latent states. It computes the probability of each observation under the known availability, semantic and style mechanisms, then averages the latent-specific cumulative incidence using the posterior weights. Filler, position and choice of an independent template carry no additional evidence. The oracle can interpret previously unseen symbols.

For nested information sets A and B, where B includes A, the population Brier improvement available from the additional information is the expectation of the squared difference of the two true conditional probabilities. This follows by expanding squared loss conditional on B. Evaluate the conditional probabilities exactly and average their squared differences over the generated observations. This last average has Monte Carlo variation. Report the unrestricted oracles separately from the operational fallback policy. A finite trained-model difference may exceed the oracle improvement when the weaker model underfits.

Required checks include all of the following.

- In null, all oracle gains are zero. In presence, the gain from content conditional on masks is zero. In outage, the test media add zero and every internal arm with the fallback agrees with structure. In selected and random, both channels have positive incremental oracle value by design.
- Validate observation probabilities and oracle results against independent enumeration. Validate event ordering, survivor reach, horizon scoring and class-weight sums.
- Rewriting hidden or delayed content, future outcomes, future vocabulary or the test period must not change a preceding fit or prediction. Test the exact training embargo and delayed-data boundary. Cross-fitting and all held-out scores use chronological partitions.
- Mutating either test channel must leave each public student and the count control unchanged for that period. Identical public queries in the same decision period must produce identical public answers. A new set of training data can legitimately change a later refit.
- Require complete matched arms and never divide only by the number of cases with both channels. Suppress any optional slice with sparse counts or complements. Do not emit case-level diagnostics.

## Analysis and decisions

Primary loss is each filing’s mean squared probability error across days 1, 3 and 7, averaged over the common test filings. Also report loss and signed mean prediction minus observation at each deadline. Conditional expected loss, computed using the generator’s true latent-specific event probability, separates forecasting error from sampled outcome noise. Signed differences subtract the comparator’s loss from the candidate’s loss. Negative favors the candidate.

The pilot uses the two disjoint development seeds in settings.py to check the implementation. It permits no statistical conclusion. Stop for independent review before the final run. Do not add, delete or exchange confirmation seeds in light of the pilot. The confirmation uses 24 independent seeds. Each seed contributes one paired mean per contrast. Report the across-seed mean, Monte Carlo standard error and Student t intervals. These describe repeat draws of this simulator. They cannot quantify real deployment uncertainty.

Three primary comparisons in selected have two-sided familywise 95% coverage via Bonferroni-adjusted intervals. The internal signal check compares both against flags. The public transfer check compares student_both against student_structure and against structure. A directional statement requires the relevant upper confidence limit below zero, for both contrasts in the public claim. Other contrasts, worlds and individual horizons are exploratory. Secondary intervals use unadjusted 95% coverage. Missing runs or failed invariants invalidate the comparison. Nobody may select a production model, relax an abstention policy, infer resident satisfaction or open a real data source from this exercise.
