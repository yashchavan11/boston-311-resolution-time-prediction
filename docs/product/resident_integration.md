# Resident service integration candidate

This is an isolated review branch. It combines the publication safeguards in `70be6b2` with the resident interface and local examples from `4bf3293`. It neither selects a deployment nor changes the private writers, scheduled collection, access, release floor or evaluation records. Keep hosted training and promotion locked. Any release needs a separate owner decision on the exact revision of each component.

## What the resident can do

| Situation | First answer | Main next step |
| --- | --- | --- |
| Already reported, ordinary page | Boston 311 has the current status. Newly filed requests can take time to appear. This link works even while the estimate service starts. | Check the official tracker without sending an identifier. |
| About to file | A middle duration for eligible services, otherwise a checked frequency or an explanation for withholding the number. The City can record a closure without fixing the issue. | Report through the official Boston 311 site. |
| Invented local example | The open-request method compares waits only at the last known open status. The next week runs from that moment. An unsupported or stale status can get no number. | Inspect an example, try an invented issue and date or follow the general City link. |

The release floor is always enforced on ordinary bundles. [Display checks](../../b311/serving/display_checks.json) further limit the filing surface to five possible duration services and 17 possible frequency services. The reviewed list alone never confers support. Illegal Graffiti remains withheld. The 30-day point still carries a development-only note and cannot justify the main estimate. There is no new eight-hour claim.

The first answer uses **no selected neighborhood**. An absent area takes the model's existing missing-category path. It has not been shown to equal an average across Boston. Offer optional refinement only when it could change the displayed line. The model uses the start of the five-minute step. Freshness uses the real question time. The API makes the wording decision before rounding the curve for return. A new question immediately invalidates a pending answer.

## One source of truth for the displayed answer

- [Filing projection](../../b311/serving/filing.py) applies the fixed membership, freshness, answer and withholding checks. The same projection is used by the web service and the invented measurement exercise.
- The public response excludes group histories, observed closure counts, closure-kind breakdowns, raw evaluation tables and operator-provided text. An administrator time override is diagnostic only and produces no resident answer.
- The [open method](../../b311/open_method.py), [screen rules](../../b311/open_screens.py) and [invented cases](../../tests/data/open_request_cases.json) retain the reviewed 0.4.2 behavior. The surface is experimental. It cannot look up a real reference. No operational bundle may include remaining-time tables.
- `data_origin` distinguishes example records from City records. `synthetic` separately indicates the isolated example interface. A signed fixture can have example data with all example routes off. It cannot certify an actual publication. The historical score, where shown, belongs to the original evaluation policy. It is never evidence for the particular fit now loaded.
- A legacy static/API mismatch must not start an estimate. The ordinary page needs the matching `filing-1` catalog and disabled trial controls. An unauthorized route returns a generic refusal without echoing a parameter. A stale or mismatched response never becomes a new result.

## Verify locally with invented inputs

From this checkout using Python 3.11, the pinned development dependencies, Node and a free loopback port, these are independent commands. Each server stays in the foreground until stopped. The offline destination must be new or empty. Keep generated material outside Git.

```powershell
python -I -B benchmarks/service/invented_city.py serve --host 127.0.0.1 --port 8765
python -I -B benchmarks/service/invented_release.py --port 8767
python -I -B benchmarks/service/invented_city.py portable "$env:TEMP\Boston311-Invented" --now 2026-12-24T17:00
node tests/js/saved_preview.cjs "$env:TEMP\Boston311-Invented"
node --test tests/js/core.test.js tests/js/answer_accessibility.test.js tests/js/evidence.test.js
python -I -B benchmarks/service/check_resident_preview.py --visitors 20
python -I -B benchmarks/service/check_filing_measurement.py
python -I -B benchmarks/service/check_warm_filing.py
python -B -m b311.ops.simulate
```

The first server offers invented statuses and a manual form. The second exercises the ordinary signed filing path using a five-round model on invented histories, with an October 2026 clock. Both bind to loopback only. The portable build verifies every field against a freshly generated fixture. It includes the prior 60 days, whole-hour answers for the last two dates, and the older dates where the specific service needs an hour to answer. The portable transport never needs a network. The general official links leave the demo if followed.

The private example directory shows each of its 17 issues once. Expand **More examples** to see the other complaint types and **Missing or outdated reports** for seven status situations. Each icon is decorative and accompanied by readable text. Opening the current issue in either form lists all choices. Type to replace the selection, or use the clear button to remove it together with its answer. Escape dismisses the list without changing a committed selection. A pending request cannot supply a result after the field changes.

The ordinary page includes local guidance for a missing, open, transferred, reopened or unresolved report. Opening those sections never sends the status to the server. The official contact details follow the [City's Boston 311 page](https://www.boston.gov/departments/boston-311).

## What the warm benchmark measures

The service computes a table of forecasts for each five-minute step. Checking whether an area could change the headline already requires evaluating all the allowed choices for an eligible service. The memory cache holds up to 1,024 serialized projections. It records a requested catalog service and five-minute step. It stores all eligible area variants together without identifying a visitor or the area they selected. Each response gets an independent copy. Every request still checks input, access, rate, model identity, freshness and time. An operator diagnostic and an open-request lookup use separate paths. A changed model during computation invalidates the answer. After waiting, the service checks the clock again and can retry once if a step or freshness boundary changed.

The warm benchmark uses a shared start for each group of twenty requests. It includes queueing, application logic, serialization and response delivery to an in-memory ASGI client. It checks every response against its corresponding warm-up example. It omits network transport and initial table construction. Report those separately, alongside the CI container test and the load on the intended host. See the [Starlette middleware reference](https://starlette.dev/middleware/) for the request and response event interface.

## Evidence required before rollout

[Operational checks](operator_evidence.md) remain applicable, with the following additional gates.

1. Keep the private reader separate from the writer. Recheck repository visibility and release identity. Verify signed pointers and bytes. A local cache cannot replace the pointer. Never overwrite an occupied output or another job's build directory. A return to an older model must preserve the floor, current operator holds and pending horizon restrictions.
2. Compare the signed manifest digest and the [serving-source digest](../../b311/serving/identity.py) with both readiness observations and model metadata. Check version, source cutoff, snapshot retrieval time, guard flags and Boston publication day. The short bundle ID alone cannot prove this. Match the separately hosted static output to the same reviewed source and exercise a real paired browser session after approval. A source digest cannot attest host settings, deployment SHA, or an independently hosted page.
3. The reader protects both in-memory slots, the two latest downloads and the last loaded fallback. It may retire only unchanged files it extracted in the same process. Prior sessions, unexpected files, changed directories and partially verified contents can remain on disk. Check disk usage independently.
4. The writer's history describes its own selection. It cannot establish when a host completed a download, used a fallback or rolled back. Even a correct final probe only establishes observed identity at the check. Never backdate a successful serving interval. Leave unknown intervals unverified. The operational model diagnostic uses exact opening time and recorded location where present. It cannot score a resident's click, confirm a visit or validate the displayed wording.
5. The [measurement exercise](../../benchmarks/service/check_filing_measurement.py) compares the served and projected answers on one invented batch. It keeps missing opportunities and abstentions in view, requires complete seven-day maturity, and scores the displayed duration or verbal deadline. Coarse outputs can remain unresolved. This is a test of measurement logic. A real shadow requires reviewed evidence of policy, deployment, observation coverage, full cohort and disclosure safety across releases.
6. The dashboard releases timing and error bands after disclosure checks. A missing upper bound on a populated slow histogram cannot mask a breach. A missing observation cannot clear an open rate alert. Operator probes accept neither redirects nor plaintext credentials outside an explicit loopback test. See [training safety](training_safety.md) for the isolated rehearsal.

The original independent assessment and the future research protocol remain separate. Neither the examples, deployment checks nor the measurement exercise starts or retries an evaluation, grants City permission, or authorizes a real alarm.
