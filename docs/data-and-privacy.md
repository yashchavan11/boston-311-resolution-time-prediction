# Data and privacy

## What the service can tell a resident

The filing forecast estimates how often an original City case reaches a qualifying recorded closure by an elapsed deadline. Some closures acknowledge a report without recording a repair. A hand-off can leave work in progress on another record. This project cannot tell whether a crew arrived, a problem was fixed or a new submission is warranted. [Boston 311](https://www.boston.gov/departments/boston-311) is the official channel for filing and follow-up.

## Where the data go

| Setting | Inputs and purpose | What may leave it |
| --- | --- | --- |
| Local examples and CI | Programmatically generated event histories with invented dates, case states and outcomes | Tested synthetic screens and aggregate software checks |
| Historical filing research | Approved structured service records from the City’s [Analyze Boston catalog](https://data.boston.gov/dataset/311-service-requests), with fixed historical cutoffs and explicit system mappings | Reviewed aggregate comparisons and a restricted serving model |
| Separate offline research | Filtered descriptions and a separate image experiment using bounded historical observations obtained through the public developer interface | Reviewed aggregate evidence and a protected text-plus-structure model for the restricted worker |
| Before filing | Structured snapshot and a verified model in a private batch | Rounded service-by-time decisions with a fixed expiration. The issue choice stays in the browser |
| Report lookup | Boston receives one reference and the network address directly from the browser | The browser verifies the public record. It can show issue, filing time and status without exposing the raw record to our servers |
| Confirmed estimate | Service index, five-minute filing slot, elapsed seconds, a contract version, consent flag, optional ordered word indices and an optional broad neighborhood index in the first hour | A checked, rounded answer or an explanation of why the guide withheld it |
| Hosted examples | Generated features for an open request, or an approved label for a status scenario | Fitted estimate or an explanation, without a reference or City request |

For open reports, the visitor selects an optional neighborhood. The guide leaves it blank unless selected. It never extracts coordinates or a street address as model inputs. An opted-in description is reduced to a sequence of codes from a 660-word vocabulary. An operator with the vocabulary could interpret that sequence. Even restricted words, issue type, approximate time and a neighborhood can identify an unusual event. The application does not save these inputs or predictions. Hosting providers process connections and operational metadata. A visitor need not be the original filer. The control specifies which features may be sent for the current estimate.

The public **filing estimator** uses structured information. The [channel experiments](../benchmarks/training_signals/README.md) generate their own English, symbols and numerical textures. The separate historical description study used local inference and fitted corrections. Its [serving path](product/cloud-guide.md) contains neither a photo model nor an indicator for attachments. The public illustration gallery uses original artwork.

Boston documents [Open311 reads](https://311.boston.gov/open311/docs) separately from its [digital service terms](https://www.boston.gov/government/cabinets/innovation-and-technology/terms-use-and-privacy-policy-city-boston-digital) and [mobile application terms](https://www.boston.gov/government/cabinets/innovation-and-technology/bos311-mobile-app-terms-service). Public access alone cannot establish rights to reuse an individual submission. The public guide uses a visitor-initiated, single-reference read. It provides no bulk search, gallery of reports or redistribution of raw tickets. The model service never receives a City reference or downstream outcome. Operational checks are isolated from the winter study. No City endorsement is implied.

## Data licensing and repository history

Boston lists the structured [311 Service Requests dataset](https://data.boston.gov/api/3/action/package_show?id=311-service-requests) under the [Open Data Commons Public Domain Dedication and License](https://opendatacommons.org/licenses/pddl/1-0/), which allows copying and redistribution of the covered data. Photos and other material from separate services can have different terms.

The default branch contains the runnable software and generated examples. Earlier commits and research branches in this public repository preserve additional material.

- City sample exports retained original fields including case references, locations, coordinates and timestamps.
- The historical evaluation writer saved a pseudonymous matching key, eligibility status and predicted probabilities. It excluded direct identifiers, locations and dates. A planned follow-up uses those saved probabilities.
- Four result tables from an early description pilot were withdrawn. They remain in Git history. Current model choices and reported results exclude that pilot. The [later language study](product/after-filing-study.md) and [current model review](product/resident-model-review.md) document separate experiments.

The winter study verifies the original project revision and evidence fingerprints. It never uses those older predictions as features. Both the study and daily publication run separately from this project’s tests. The [source archive](source-verification.md) contains only one selected version. The underlying City data can change over time. Refer to the City for the latest status of a case.

## How time and source identity are handled

1. Match the catalog dataset and resource identity to a previously reviewed source. Verify the response, the intended City storage path, the new-system schema, the approved field order and the timestamp interpretation. Refuse an unfamiliar host, ambiguous resource, truncated delivery or changed clock.
2. Keep only the reviewed 22-column projection in the restricted operational path. Distinguish the source-byte digest from the projected-byte digest. A file can change in a discarded field without changing the model input. Record the actual receipt time separately from the start of the download.
3. Apply the [source adapters](../b311/adapters), [service map](../b311/mappings/service_legacy_to_new.csv) and [clock rules](../b311/clock.py). Historical model training uses compatible legacy cases from January 2023 onward, respecting service migrations and source-specific recording stops. The live target is the newer system.
4. Reconstruct the information visible at prediction with [exclusive cutoffs](../b311/asof.py). The original filing time determines elapsed outcomes. The public display clock uses five-minute steps. The published cutoff, model creation, actual serving interval and client clock describe different events.

The runnable adapters in this edition accept generated inputs in memory. No repository command needs the City export. The operational integration and the evidence store have separate permissions.

## What is intentionally excluded

Historical records can contain addresses, request references or identifying combinations. The default source tree excludes case tables, keys, fitted artifacts, raw forecasts, free text, pictures and small-group histories. The research review suppresses small counts, their complements, unstable tails and recoverable differences across related tables. Protected results remain withheld if one value could be inferred from another.

A held service can have abundant data. For example, Illegal Graffiti failed a service-level check and receives no number. The [City’s program description](https://www.boston.gov/departments/property-management/cleaning-graffiti-city-boston) also documents a winter interruption. That context supports caution, but does not establish the reason for any model error.

## Browser behavior

**Filing.** The [filing reader](../b311/serving/static/beta.js) retrieves all choices from one endpoint while the filing section is visible. The request can reveal that the section was opened. Searching and selecting an issue happen locally. This filing panel uses no tracking pixels, analytics events, accounts or neighborhood input. An issue change, stale clock, suspended tab or failed verification invalidates the displayed answer.

**Lookup.** The [client](../deploy/resident/lookup.js) never puts a reference in the guide's URL. It makes one direct request to the City when asked. The browser checks visibility, matches the returned reference and verifies the status, then discards the raw record. It never displays the address, description, media or City notes. Switching away clears the interface. The manual form does not contact Boston.

**Forecast.** The visitor confirms that the issue and time are correct and that the case has stayed open without a transfer or reopening. An unchecked description choice is visible at entry. On a verified match the visitor can still change it before requesting an estimate. When wording is ineligible the guide disables the control and explains why. Filtering takes place locally. A service and fine-grained timing can identify a report when combined with outside records. The selected word indices can be translated back into words. Filtering cannot guarantee anonymity.

**Operations.** The [reader](../deploy/resident/app.py) invokes a private worker using its own service identity. The application does not persist visitor inputs, lookups, predictions or outcomes. The two Cloud Run services exclude HTTP request logs from the default project sink. Boston and Google can process connection metadata and retain their own infrastructure records. The consent setting controls the guide's browser flow. The worker cannot independently prove that a visitor owns the report.

## What the data cannot establish

Published requests are a selected subset. In a permitted earlier comparison, about 4% of filings were absent from one source and disproportionately open. If a fraction $m$ is missing, the full rate is $(1-m)p + mq$ for observed rate $p$ and unknown missing-case rate $q$. Even good calibration on observed filings cannot determine $q$. Release monitoring must distinguish a change in reporting mix from a change in how fast cases close.
