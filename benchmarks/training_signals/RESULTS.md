# Training-only signals · evidence and limits

## The decision

Keep the public inputs and production model unchanged. The internally observed benefit in the stable simulation did not survive all the comparisons required for transfer. A structured fallback for missing material also changed the training targets. Correcting that assumption improved one comparison without establishing a gain over ordinary training.

All measurements below are synthetic. Lower Brier loss is better. A difference subtracts the comparator from the candidate. Each filing has equal weight and each of its one-, three- and seven-day deadlines has equal weight. A filing counts in every arm, even when material is absent. The empirical counting curve is held fixed across fitted arms.

## 1. When content is visible at prediction

In the primary simulation, availability depends on an underlying difficulty that also affects the endpoint. Among other controls, a flags-only model can use the fact that a channel is available. A separate model receives the actual noisy cues.

| Primary contrast, 24 independent seeds | Mean difference | Adjusted interval |
| --- | ---: | ---: |
| Both cues minus flags only | −0.003564 | −0.003840 to −0.003288 |
| Public student of both cues minus public student of structured teacher | −0.000011 | −0.000042 to +0.000021 |
| Public student of both cues minus ordinary structured training | +0.000081 | +0.000011 to +0.000151 |

The first contrast corresponds to 1.85% less loss than flags alone. The direct model saw the content at inference. In the same simulation the flags alone reduced loss by about 0.003651 versus structure. Treating all improvement as message or image understanding would misattribute roughly half of the gain to content.

| Secondary scenario | Both cues minus flags, mean Brier difference |
| --- | ---: |
| Content carries no information about the outcome | +0.000089 |
| Only availability is informative | +0.000077 |
| Availability is independent and both cues have signal | −0.005231 |
| Writing style and lighting change in later weeks | +0.002101 |
| Both inputs disappear at prediction | 0.000000 |

The outage result follows from the explicit fallback. The shift result is a designed failure mode. It does not estimate the chance that real Boston usage will change. In the selected scenario, adding geometric cues to symbols reduced loss by 0.001134. Adding symbols to geometric cues reduced loss by 0.002423. These are secondary comparisons.

## 2. When content is available only during training

The original teacher replaced its prediction with the public model's estimate whenever neither channel was present. When missingness is informative, those filings form a distinct group. The follow-up retained the teacher's estimate for that group while keeping the student's inference inputs the same.

For an ideal teacher, the change from using the fallback instead of keeping the group estimate is half the probability that neither input is available, multiplied by the gap between the public and missing-group hazards. Condition on being at risk at each interval. Direct enumeration agreed with this calculation across all 24 contexts. The largest shift in the closure component of the softened target was 1.70 percentage points. It is a conditional target probability. The table below measures the final student's Brier loss using the opposite comparison direction.

| Student trained with content minus comparator, 48 fresh seeds | Mean difference | Adjusted interval |
| --- | ---: | ---: |
| Original teacher fallback | −0.00001921 | −0.00003510 to −0.00000333 |
| Teacher with availability flags alone | −0.00000372 | −0.00000845 to +0.00000102 |
| Teacher with public structure alone | −0.00002251 | −0.00003469 to −0.00001033 |
| Ordinary training with observed labels | +0.00006667 | +0.00003043 to +0.00010292 |

The correction helped relative to the old teacher. The comparison with availability remained uncertain. Against ordinary training the corrected student increased mean loss by about 0.034% relative. Its conditional expected loss increased by 0.00005342 in the same comparison. The proposed transfer claim fails.

## Reading the intervals

The unit of inference is an independently generated population. Within a population every method uses the same 3,584 later filings, including the same missing material and the same competing exits. The analysis uses paired differences and Student t intervals across seeds. Bonferroni adjustment gives individual confidence levels of 98.33% for the three first-study comparisons and 98.75% for the four follow-up comparisons. These estimate simulation uncertainty within each family. They cannot quantify real-world uncertainty.

## Important assumptions

- The language is a frozen system of symbols. The vision extractor uses the simulator's known patch widths and brightness levels to set thresholds. Its access to this deliberately simple design makes it an engineering check of cue recovery.
- The public inputs are 24 simulated context cells. The learner is a regularized multinomial model blended with a common count curve. Neither the live trees nor Boston's service taxonomy enter the comparison.
- All outcomes are mature. Transfer and closure end the risk set. Publication delays, omitted records, redactions, changed taxonomies and real incident linkage could all change performance.
- The controls manipulate availability and the content relationship. The shuffle can exchange examples across an entire test block. It is diagnostic only.
- Results support no permission, real-data integration, model promotion, shadow run or change to the winter study.

## Evidence fingerprints

The raw JSON reports remain local and contain aggregate metrics by seed. The following SHA-256 values identify the measured reports on the reference environment. Floating-point or library changes can affect exact output on another platform.

| Record | SHA-256 |
| --- | --- |
| Original confirmation | `6bdcf2905ee9924f071297859476b78960d9e3104be9eaf7a751b307195a1afa` |
| Follow-up confirmation | `96e814be3dd184c013eaec86b9d5b4aa62c863643f3ec669bd60c16496eb51e5` |
| Original source | `900153179c08de2d647e59215266fe4099df725a91cf3105a8f7af2152cccf52` |
| Follow-up source | `02b3b656aeabd28c16dfa77700a8e4ba30bdad021997df9a9002d3d45afd3054` |
