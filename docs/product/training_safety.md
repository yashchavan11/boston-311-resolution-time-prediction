# Training authorization on the integration branch

**Operational training and promotion are locked.** The current project has no independently verified pair of historical development inputs and matching development-only operations history. A source date alone cannot establish what is in a registry or forecast log. The ordinary CLI refuses both commands before opening either store. The programmatic checks run before candidate work or approval can read the store.

## Admission and rollback

The review path now checks the operator pause before approval and again after installation, immediately before switching the active selection. A pause during the independent confirmation makes that confirmation fail and triggers the existing policy-checked rollback. Recheck restrictions after installation. A pause cannot authorize a different selection or erase an existing hold.

Concurrency and sample size answer separate questions. The performance receipt requires 20 concurrent requests and enough completed observations to support a nearest-rank 95th percentile. At 219 responses the upper tail is too small. At 220, the rank is 209 and 11 positions remain above it. The same 250 ms latency limit applies. Generated measurements can exercise this validator only.

## Two offline rehearsals

In a development checkout with the test fixtures available, run `python -B -m b311.ops.simulate` without arguments. It generates invented cases, fits a small seeded instance of the released recipe and uses the existing bootstrap, refresh, training eligibility and rollback functions. The shipped release floor stays in force. One simulated refresh supplies insufficient mature evidence, so the correct challenger decision is to wait.

The command uses its own temporary folder. It accepts no input files, existing store, output path, study dates or delivery destination. It checks pause handling and duplicate delivery and reports only categorical outcomes. No measurements, operator approvals or production artifacts result. Earlier historical simulation records remain separate and unchanged.

For the full comparison use the development environment on the integration branch.

```sh
python -B -m benchmarks.service.retraining_rehearsal
python -B -m tests.test_retraining_rehearsal
```

The [full exercise](../../benchmarks/service/retraining_rehearsal.py) generates two source systems and replays daily morning observations with a noon Boston handoff. It reconciles every mature filing against the generated source, including those without answers, then verifies that all three methods are scored on the same answered filings. The review cutoff precedes the first comparison filing. The three-round fit for a possible later release is separate. Both use generated records and the same evaluated recipe. The release floor and the 3,000-request comparison minimum stay in force.

On the fixed example, the comparison clears the size check and the challenger loses to the simple service curve. The decision is **reject**. The active selection stays unchanged. The exercise therefore does not exercise a budget approval or post-switch rollback. The [focused gate tests](../../tests/test_ops_pipeline.py) cover those branches with separate, smaller fixtures. No exercise establishes real-world superiority, delivery, or permission to fit a real model.

The [full test entry point](../../tests/test_retraining_rehearsal.py) runs the slower writer exercise explicitly. Ordinary test discovery runs only the fast timing, coverage and failure checks. Both commands refuse external data and existing stores.

## Why the test fixture can exercise the gates

The test harness explicitly supplies generated, in-memory snapshots to `training_guard.synthetic_store` before bootstrap, using a new child of its temporary workspace. The process binds that exact store instance, its original directories, the snapshot objects and a fingerprint of their frames and metadata. Selecting a snapshot by name only retrieves a previously bound object. A different process, copied store, changed frame, substituted directory or linked file cannot inherit authorization.

This exception trusts the fixture author to supply only invented inputs. It prevents accidental use of an ordinary store. It cannot certify the origin of arbitrary data supplied by code running in the same process. Never pass operational inputs to the fixture constructor. No file marker, command argument, environment variable or job trigger confers permission.

Any future historical route needs a separate review of approved source and store provenance before opening records. It must bind the exact snapshot versions, permitted cohort, matching observation history, verified activation intervals and filing display policy. A replay or a synthetic pass does not establish these facts or authorize a release.
