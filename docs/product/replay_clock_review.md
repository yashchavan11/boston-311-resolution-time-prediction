# A clock-boundary error in historical feature reconstruction

**Correction after the historical studies.** This change applies to future feature construction. The previously published results, fitted models, deployment approvals and follow-up locks remain attached to their original code. No reserved or prospective outcome was read to find or test this issue.

## A counterexample

Consider an invented filing on Saturday, March 7, 2026 at 08:15 in Boston. The clock advances on Sunday. By Sunday 08:30, a calendar day and 15 minutes have passed on the wall clock, but only 23 hours and 15 minutes have elapsed. A Sunday 09:00 closure arrives within 24 elapsed hours of filing. A historical export inspected later can contain that closure. The Sunday 08:30 forecast must not use it.

The old feature builder counted the opening in the one-day support window and used its eventual elapsed duration to decide whether it closed quickly. This could count an event exactly at or after the cutoff in the numerator. An earlier source truncated at the cutoff correctly omitted that event. Tests reproduced the disagreement before the fix.

## Revised computation

Keep the original 56-day Boston calendar support window and history thresholds. A qualifying quick closure contributes only after the later of its calendar eligibility boundary and its actual recorded exit. The left edge of the opening window remains inclusive and the right edge exclusive. This is a predictor of historical service pace. The calendar rule can include an opening with slightly less elapsed follow-up at a spring change, so its meaning differs from an evaluation restricted to fully mature cases.

The revised table also distinguishes “not yet observed” from “zero recent events.” The first appearance exactly at a cutoff cannot establish history. A neighborhood visible only in later records must behave like one absent from the source then. Finally, time since a publication uses elapsed UTC hours, so an overnight clock change can produce 23 or 25 hours of age.

[Generated tests](../../tests/test_publication_time.py) exercise both clock changes, closures exactly on the cutoff, the inclusive 56-day edge, an ordinary day, future categories and equivalence to an independently truncated table. The fixed review artifact for the static beta predates this change. Its signed state represents a single observation and cannot use an exit that has yet to appear. Historical training inputs may still be affected. The magnitude of any effect on earlier performance remains unknown. Never recompute the previous evaluation to measure it.

A future retraining comparison should identify the new feature implementation explicitly, verify calendar and elapsed-time semantics on a new development window and check the model again in shadow mode. A software correction alone cannot authorize promotion.
