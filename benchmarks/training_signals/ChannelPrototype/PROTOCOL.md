# Internal filing-time text and image pipeline

## Question

Can a tabular hazard model recover a deliberately planted signal from ordinary strings and noisy pixel arrays, while ignoring repeated filings and later material? Does removing decorative cues reduce sensitivity to a controlled change in style? Every person, place, phrase, incident and array is artificial. This tests software and inference boundaries. It cannot predict the performance of a model on Boston photos or narratives.

This specification is fixed before measuring. It follows a simpler signal simulation and an experiment on using extra inputs only during training. The endpoints concern direct internal prediction when filing content is available. No input on the public site changes. The study has no file reader for content, network service, cache of representations, external weights or model export. Program and settings hashes must match between pilot and confirmation. The earlier synthetic scripts remain unchanged.

## Population and data availability

Use the original simulator's service, time, public load, common random numbers, access and extent cues, channel availability, three outcome classes and six environments. Use its fixed 24 weeks and 64 first filings per day. Use distinct new seeds. Keep the earlier calendar and eligibility settings. All 3,584 later opportunities per population are evaluated in the same order. An ideal reference never trains a model.

The renderer translates the artificial cue symbols into short invented reports. Semantic cues describe access via either a narrow approach or a wide approach. Additional style appears in case and punctuation. The shifted scenario replaces half the later semantic templates and reverses the relationship between style and difficulty. A synthetic grayscale sensor creates textured fields containing a randomly positioned, rotated, noisy region. Region size encodes the noisy extent cue and image brightness carries style. This is a numerical surrogate for the engineering problem of image extraction. It is deliberately easier than real imagery.

First record one synthetic filing per simulated incident. Add later reports of a subset of incidents, including duplicates on the far side of a split. Use the earliest unambiguous filing, even when rows arrive in another order. For every modality require an original observation with creation and availability times both at or before filing. Reject a revision that backdates creation while becoming available later. Exclude all duplicate, closing and follow-up content. No raw event key, receipt date, failure reason, absent value or future timestamp can enter the encoder. Explicit presence flags record whether a channel is available.

## Fixed arms

| Arm | Inputs |
| --- | --- |
| Structured | The same 24 public contexts as in the first study |
| Availability | Structured and the two visibility flags with their interaction |
| Text | Availability and lowercased word unigram and bigram TF-IDF learned only on prior visible training messages |
| Pixels | Availability and contrast-normalized intensity and gradient summaries |
| Combined | Both text and pixel features with availability |
| Style | Combined plus raw punctuation, capitalization, image mean and image variation |

The combined arm is designed to discount surface style. The image encoder receives only pixel arrays and a visibility flag. It uses no known patch sizes, locations, renderer parameters or semantic threshold. It estimates normalized shape statistics and a gradient orientation histogram. Both single-channel arms use Availability for queries lacking their channel. Combined and Style use Availability for rows lacking both. A declared channel-system outage uses Structured for every downstream answer, as missingness from an outage has different meaning. This is an operational switch fixed by the synthetic scenario. It is never inferred from predictions.

Use four expanding 14-day test blocks starting at artificial days 112, 126, 140 and 154. Fit from days strictly less than the prediction block start minus seven. Keep only at-risk intervals for training, without admitting early exits before the same embargo. Use one pooled three-class LightGBM model per arm and block, with an explicit interval indicator. Use a common fixed training budget, no tuning, validation-based stopping or feature sampling. Predict all intervals, then convert the competing conditional hazards to cumulative closure incidence. Preserve the original daily service and slot count curve, the common mature histories, and the equal-weight mixture in every arm.

## Evidence and decisions

The primary endpoint is paired mean squared closure-probability error at one, three and seven days on the same complete filings. Negative differences favor Combined. Use the selected-availability world for three contrasts against Availability, Text and Pixels. In the shifted world compare Combined against Style. Report 98.75% paired Student t intervals for these four primary contrasts across independent seeds, with a 5% Bonferroni family. The all-filing denominator includes unavailable channels. We will report the incremental claim only if each corresponding upper limit is negative. A successful style test can support a mitigation under these designed conditions only. It cannot establish invariance to an unknown shift.

The random, null, availability-only, channel-outage and remaining shifted comparisons are diagnostics. Report the loss against Availability under no true content effect even if the result is adverse. The outage fallback must reproduce the structured predictions exactly. Count calibration by deadline and compare training-only versus joint availability through aggregate diagnostics. Do not translate any benefit to data we have not obtained, use it to change a live method, or present it as a result of the frozen study.

## Conditions that stop measurement

Require no overlap between all three protocols' seeds, identical populations, no shared incident across folds, unique and on-time original inputs, training-only vocabulary, masked late or absent arrays, unchanged earlier predictions after future edits, independent channel ablations, exact outage behavior and finite monotone curves. Reject unknown arguments, custom input paths, external connections, invalid settings or partial seed sets. Save only per-seed aggregate metrics and integrity evidence in local files. Retain every result including failures and null controls.

Study design choices are in settings_channels.py. All code and tests are public-input independent. No City access or request lookup is part of this exercise.
