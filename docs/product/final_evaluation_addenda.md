# Addenda to the final evaluation

The final evaluation, its results and its write-up (`final_evaluation.md`, `reports/final_evaluation/`) are frozen as they were on 22 December 2026. Nothing here changes them, and no outcome of a reserved case was read to produce this page. It records what was added afterwards.

## A1. Coverage after the decision

The evaluation reported that 90.3% of reserved requests are supported. That figure counts every request whose issue type has enough history, and it was the pre-registered criterion R6. The evaluation then held one issue type back. Counted again with that applied (`benchmarks/new_system/coverage_after_restrictions.py`, opening times, issue types and stored statuses only):

**Reserved period, 17,535 requests**

| | Before the decision | After the decision |
|---|---|---|
| Get a forecast | 15,838 (90.3%) | 15,555 (88.7%) |
| Get counts of recent cases, no forecast | 1,428 (8.1%) | 1,711 (9.8%) |
| Get no number | 269 (1.5%) | 269 (1.5%) |

The difference is the 283 Illegal Graffiti requests that had enough history for a forecast. 88.7% is still above the 85% the plan required.

**The last four weeks before 22 December, 16,620 requests, against the bundle that would be released today**

| | Requests | Share |
|---|---|---|
| Get a forecast | 15,549 | 93.6% |
| Held back by the decision (Illegal Graffiti) | 269 | 1.6% |
| Too new or too few cases: counts only | 612 | 3.7% |
| No number | 190 | 1.1% |

Of 105 issue types in the City's file, 40 get a forecast, 21 get counts and 44 get no number. Most of the 44 are rare: together they are 1.1% of requests.

## A2. How the decision is enforced

The decision is: release the chosen recipe, show counts only for Illegal Graffiti, and show the 30-day figure labelled as not yet checked on reserved cases.

It is enforced twice, by parts that do not rely on each other.

1. **The job applies it when it builds a bundle.** `holdout.release_policy()` reads the decision from the verified completion record. `release.apply_policy()` turns a held-back issue type into "counts only" whatever its history, and the policy travels inside the bundle, so a daily rebuild keeps it. An operator can hold more issue types back, with a reason, and can lift only their own holds.
2. **The service refuses any bundle that shows more.** `b311/release_floor.json` ships inside the service's code and is checked against the evaluation record by a test. Before the service or a job puts any bundle in service it runs `check_floor`, which looks at what the bundle would actually show, not at what the bundle says about itself. A forecast for a held-back issue type, an unlabelled 30-day figure, a horizon beyond what was released, or another recipe is refused, and the previous bundle keeps serving.

**Checked on the actual bundle** (built from the City's file of 22 December, 9.2 MB, 40 issue types with a forecast):

- Illegal Graffiti has 541, 540 and 563 recent cases old enough for the 1-, 3- and 7-day questions and 488 a month old. The support rule needs 100, 100, 100 and 30. On history alone it would get a forecast. It shows counts: 121 of 541 closed within a day, 271 of 563 within a week.
- The API answers it with status "limited", no estimate, and says why. The page says "No forecast is shown for this issue type, because its forecasts missed the last accuracy check".
- The same data bundled without the decision gives Illegal Graffiti the status "supported", and the service refuses that bundle: "Illegal Graffiti must show counts only (final evaluation), and this bundle would show a forecast for it".
- Every 30-day figure carries, under its own bar and in the API, "validated on development data only" and the date of the check.

**Regression tests** (`tests/test_evaluation_decision_enforced.py`, 19 tests). A held-back issue type with twelve cases a day is followed through 45 daily refreshes, a restart of the service, retraining, promotion of the retrained model, the refresh after promotion and a rollback. It never gets a forecast, and none is ever stored for it. Then every route around the decision is tried: a bundle built without the policy, a bundle whose policy claims nothing is held back, an earlier unrestricted bundle put back by name, a daily job that loses the policy, a challenger of another recipe, and an operator's "restore". Each is refused.

## A3. What happens on 20 January 2027

`benchmarks/new_system/thirty_day_check.py` scores the stored 30-day forecasts and writes its result once. `holdout.release_policy()` reads that result: if the check passed, the 30-day figure loses its label, and if it failed, the figure is removed. Either way the floor file is regenerated with `python -m b311.holdout` and the change goes through Git.
