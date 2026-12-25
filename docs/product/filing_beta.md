# Public filing beta

The resident page and the demonstration have different purposes. The live page links to Boston 311 for status checks. Before filing, a resident can select an issue type and see the model’s current rounded answer. No reference, location, account or free text goes to the model. Choosing an issue never triggers a network request. The label search stays inside the page.

## Why batch scoring works

With no location selected, the served question has only two variable inputs, the issue type and the filing clock. That permits one private batch on the exact five-minute grid of the [filing API](../../b311/serving/filing.py). The private job fits no new tree. It verifies the approved signed model, recomputes the allowed counting component only when a new source is verified, and scores the possible questions. The browser selects a checked phrase on the current UTC slot. No public API remains responsible for inference. This saves cold-start time and avoids a log of residents’ choices.

The [private renderer](../../b311/ops/beta_pages.py) uses the same estimator, release decision and display membership as the API. In addition to the standard support requirements, it withholds the number if any primary horizon has fewer than eleven observed closures or nonclosures in its service support window. The published format contains no histories, model parameters, raw probabilities, individual forecasts or neighborhood data. Illegal Graffiti always receives no estimate. A service that lacks support remains in the menu. No public beta accuracy or coverage estimate follows from historical evaluations using different display rules.

## Confirm a release

1. Verify the exact product commit and code package before import. The private workflow uses a separate job for deployment. The static host never acquires repository, publication or model credentials.
2. Check the independent [recount approval](approved_recount.md), encrypted restoration, release floor, operational holds, active announcement and private model. A previously signed release may supply its fitted trees for a new count. It can only supply initial browser answers inside the freshness window.
3. Build a grid with one row per fixed issue, indexed by elapsed five-minute instants. Compare the shared renderer against the ordinary prediction path. Score the midpoint, first and final accepted positions identically. Skip both occurrences of an ambiguous local filing hour. Reject other inconsistencies.
4. Recheck the private predecessor, announcement and receipt. Verify the public projection again without credentials. Hash each reviewed frontend file and the canonical decision file. Seal only `index.html`, `beta.js`, `beta.css` and `decisions.json`. An intervening file change stops deployment.
5. Confirm the remote four-file digest, server clock and freshness. A separate browser check must confirm the tracker, the issue selector, the withdrawal and typical answer presentation. A valid deployment establishes delivery at observation time only.

## Time and limits

The exclusive end is at most 36 hours after source cutoff and also respects the earlier catalog and event freshness limits for a fresh recount. The start and end use five-minute UTC boundaries. The visible cutoff is Boston time. The page reconciles the client clock and origin clock, expires between refreshes, clears stale answers when hidden and blocks a cached regression it has already observed. A new browser has no previous version to compare. The bounded validity window limits that risk. Previously downloaded answers cannot be recalled.

The older Render image and staging writer must stay off until separately reviewed. No Page deployment constitutes a successful probe of that API, restoration of an older model, genuine alarm drill, model promotion or proof of future accuracy. If a check fails, keep the prior approved build only within its expiry. The tracker and contact guidance remain usable without any model. For urgent withdrawal, remove the public deployment and confirm it is unavailable. Never move a forecast clock forward to extend a release.

[Browser tests](../../tests/js/beta.test.js) · [Renderer and parity tests](../../tests/test_beta_pages.py) · [Source controls](source_evidence.md) · [Conditional and filing comparisons](resident_integration.md)
