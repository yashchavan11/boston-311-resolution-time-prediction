# Data and privacy

## What the service can tell a resident

The filing forecast estimates how often an original City case reaches a qualifying recorded closure by an elapsed deadline. Some closures acknowledge a report without recording a repair. A hand-off can leave work in progress on another record. This project cannot tell whether a crew arrived, a problem was fixed or a new submission is warranted. [Boston 311](https://www.boston.gov/departments/boston-311) is the official channel for filing and follow-up.

## Which data reach each product?

| Setting | Inputs and purpose | What may leave it |
| --- | --- | --- |
| Local examples and CI | Programmatically generated event histories with invented dates, case states and outcomes | Tested synthetic screens and aggregate software checks |
| Historical filing research | Approved structured service records from the City’s [Analyze Boston catalog](https://data.boston.gov/dataset/311-service-requests), with fixed historical cutoffs and explicit system mappings | Reviewed aggregate comparisons and a restricted serving model |
| Separate offline research | Filtered descriptions and a separate image experiment using bounded historical observations obtained through the public developer interface | Reviewed aggregate evidence and a protected text-plus-structure model for the restricted worker |
| Resident beta | A restricted snapshot of the current system and a verified fitted model | The page, styles, script and a short-lived grid of approved display categories |
| Hosted example guide | Ten invented scenarios. One short example label per explicit action | A rounded answer or a reason for withholding it. No real report, entered narrative, photo or arbitrary request goes to the model |

The public **filing estimator** uses structured information. The [channel experiments](../benchmarks/training_signals/README.md) generate their own English, symbols and numerical textures. The separate historical description study used local inference and fitted corrections. Its [serving path](product/private_resident.md) contains neither a photo model nor an indicator for attachments. The public illustration gallery uses original artwork.

Boston documents [Open311 reads](https://311.boston.gov/open311/docs) separately from its [digital service terms](https://www.boston.gov/government/cabinets/innovation-and-technology/terms-use-and-privacy-policy-city-boston-digital) and [mobile application terms](https://www.boston.gov/government/cabinets/innovation-and-technology/bos311-mobile-app-terms-service). Public access alone cannot establish rights to reuse an individual submission. The hosted guide has no public case lookup. A separate, owner-operated computer can check one reference with an explicit user action. It excludes protected filing dates and does not feed the study or the public reader. No City endorsement is implied.

## Why the source is private

The Git history contains request-level records retained to verify a completed historical evaluation. A separate follow-up requires the saved predictions themselves. The winter study checks the exact project revision and fingerprints of the earlier evidence before a real attempt. The old predictions play no role as model features in the winter forecast.

Routine edits create later commits while preserving the original revision. Removing the evidence from the older commit would change its identity and invalidate the current checks. A release of repository history would need a separate privacy review and a verified private way to retain the original evidence. The runnable examples use generated cases and exclude that archive.

Older commits also contain real sample exports. A clean default tree cannot establish that a branch history is suitable for public access. Before changing visibility, inspect every reference, backups, recovery dependencies, cached artifacts, check logs and any public copies. A [source-only review](source-verification.md) checks one proposed distribution. It cannot change the history of a repository or replace the private evidence store.

## How time and source identity are handled

1. Match the catalog dataset and resource identity to a previously reviewed source. Verify the response, the intended City storage path, the new-system schema, the approved field order and the timestamp interpretation. Refuse an unfamiliar host, ambiguous resource, truncated delivery or changed clock.
2. Keep only the reviewed 22-column projection in the restricted operational path. Distinguish the source-byte digest from the projected-byte digest. A file can change in a discarded field without changing the model input. Record the actual receipt time separately from the start of the download.
3. Apply the [source adapters](../b311/adapters), [service map](../b311/mappings/service_legacy_to_new.csv) and [clock rules](../b311/clock.py). Historical model training uses compatible legacy cases from January 2023 onward, respecting service migrations and source-specific recording stops. The live target is the newer system.
4. Reconstruct the information visible at prediction with [exclusive cutoffs](../b311/asof.py). The original filing time determines elapsed outcomes. The public display clock uses five-minute steps. The published cutoff, model creation, actual serving interval and client clock describe different events.

The runnable adapters in this edition accept generated inputs in memory. No repository command needs the City export. The operational integration and the evidence store have separate permissions. The Git history is sensitive and remains restricted.

## What is intentionally excluded

Historical records can contain addresses, request references or identifying combinations. The release excludes case tables, keys, fitted artifacts, raw forecasts, free text, pictures and small-group histories. The research review suppresses small counts, their complements, unstable tails and recoverable differences across related tables. Protected results remain withheld if one value could be inferred from another.

A held service can have abundant data. For example, Illegal Graffiti failed a service-level check and receives no number. The [City’s program description](https://www.boston.gov/departments/property-management/cleaning-graffiti-city-boston) also documents a winter interruption. That context supports caution, but does not establish the reason for any model error.

## Browser behavior

The [filing reader](../b311/serving/static/beta.js) downloads the same approved answer grid for every visitor. Selecting and filtering an issue takes place locally. There are no tracking pixels, analytics events, accounts or case-number fields. The public site does not request a neighborhood. General City links omit search input and use a no-referrer policy. The hosting provider still receives normal web requests and may retain access logs.

The browser invalidates an answer after an issue change, a stale or contradictory clock, a suspended tab or a failed verification. Expiry stops the page from showing a number. It cannot recall a previously downloaded copy.

The [illustrated demo](../deploy/reader/gateway.py) has a different delivery path. The reader checks a fixed input shape and accepted labels, then starts a fresh authenticated request to one private model service. It forwards no visitor credentials or browser headers. The public response omits internal service names and update fields. Standard connection metadata can reach the hosting provider. Service-specific exclusions minimize stored HTTP request logs in the default project sink. The application emits a small vocabulary of operational events and elapsed times, with no message body or forecast. Infrastructure, traces and audit records remain separate. These controls do not guarantee anonymity.

## What the data cannot establish

Published requests are a selected subset. In a permitted earlier comparison, about 4% of filings were absent from one source and disproportionately open. If a fraction $m$ is missing, the full rate is $(1-m)p + mq$ for observed rate $p$ and unknown missing-case rate $q$. Even good calibration on observed filings cannot determine $q$. Release monitoring must distinguish a change in reporting mix from a change in how fast cases close.
