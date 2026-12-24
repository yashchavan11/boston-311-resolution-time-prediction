# Resident preview

The private preview answers a new filing and a request that is already open. It uses an invented city for both paths. It cannot check City ticket numbers, show an actual resident’s status, or file a request. A closure in a City record and a repair are different events.

## Try it privately

In a Python 3.11 environment with the existing test requirements, run the following from the checkout root.

```powershell
python -B benchmarks/service/invented_city.py serve --host 127.0.0.1 --port 8765
```

Open [the loopback preview](http://127.0.0.1:8765/). Stop it with Ctrl+C. The server creates a temporary synthetic fixture, ignores hosted bundle readers, and refuses non-loopback binding. Its synthetic model version and snapshot marker must both match before examples or the manual form are enabled. Keep the preview local. Do not supply real request information.

- **Pothole** shows a normal wait with the weekly estimate, its timing and one City link.
- **Illegal Parking** illustrates an unusually long wait with the number withheld.
- **Reopened** explains why the first opening time cannot be treated as a continuous wait.
- **More examples** includes just filed, transferred, unknown, missing, removed, unavailable, closed and stale cases.
- **Enter an issue and date** takes a service and date. It assumes the request is still open. The user can supply a Boston time when it changes the answer.
- **I’m about to report it** offers a duration or a frequency only for reviewed services. Other cases receive an explanation.

## Limits on the answer

For an open case the relevant group consists of comparable requests that were still open at that age. With cumulative recorded closures C, cumulative hand-offs H and age t, the uncalibrated next-week probability is

```text
(C(t + 7) - C(t)) / (1 - C(t) - H(t))
```

A recent ratio then adjusts the probability. The reviewed method and wording are from contract 0.4.2 on `research/request-signals` at `f44cf1a`. The method files and the invented cases are checked against the source. The service layer also verifies that the optional data matches the bundle time, supported services, grid and age bands. It disables only the optional feature for an unusable payload once all file hashes have passed.

The clock stops at the known open status. If a status covered less than an hour but the case is older now, the preview cannot assume it remained open to the first checked age. It withholds that estimate. A status or counting file older than 48 hours, future timestamps and counts made after the known status also preclude an open estimate. The filing path keeps its own 96-hour expiry. The release floor and the restriction on Illegal Graffiti are unchanged.

For day-only input the service checks that the answer is stable across possible filing minutes. A day may include 23 or 25 hours. Monotone closure and survival curves bound the weekly probability on an interval. If the bounds give the same wording, the interval is settled. Otherwise the service narrows the interval and checks individual minutes as needed. If the comparison is stable but the frequency varies, the frequency is withheld. The person can supply a time. Ambiguous or nonexistent Boston clock times are rejected.

For new requests the two service lists in `b311/serving/display_checks.json` follow section 2.9 of `new_modeling_research.md` on `research/new-modeling` at `5975d2f`. Five services may receive a duration and 17 may receive a frequency. The recommended list manually demotes Illegal Dumping or Disposal after inconsistent earlier checks. Do not cite the mechanical six-service coverage table as the coverage of these five. Decisions use the model output before serialization rounding.

These are development choices. The recorded historical open-method comparison used fold ratios, excluded DST-crossing comparisons and predates the reopened screen. The 19 judged frequency bins were assessed on the development sample using age-capped point estimates. They do not establish future calibration or predict whether an individual problem will be fixed.

## Privacy and replay

Only scenario names travel to the example endpoint. It rejects a reference, an unlisted scenario or extra fields. No visitor selection is persisted by the page. The only cross-site links are general City destinations with no private parameters or referrer. Public API output is rebuilt from reviewed fields. Historical service counts, closure-reason fractions, small-group data, free-form evaluation tables and raw remaining-time probabilities are withheld. The release floor can permit counts internally without authorizing disclosure across multiple days and horizons.

The saved static preview replays whole-hour choices only for today and yesterday. Use the live local service for minute-level tests. The builder refuses a populated target folder. Never put any recording, private bundle or source request data in a public artifact.

## Checks

```powershell
python -B -m pytest -p no:cacheprovider -q tests/test_resident_interface.py tests/test_public.py tests/test_lookup_and_routes.py tests/test_open_request_contract.py tests/test_resident_answers.py tests/test_preview.py tests/test_front_end_logic.py
node --test tests/js/core.test.js
python -B benchmarks/service/check_resident_preview.py --visitors 20
```

The timing command exercises the real ASGI routes in process against invented requests. Each route has 240 calls so both sides of its 95th percentile have enough observations. It measures only the local fixture and application. Deployment latency, real visitor isolation, screen-reader usability, and new-request calibration each need separate evidence.

The optional browser scenarios in `tests/browser/pages.e2e.js` cover a narrow viewport, desktop reflow, keyboard navigation, request cancellation, and restoration of a page from browser history. They are separate from ordinary unit tests. A browser walkthrough is not resident usability research.
