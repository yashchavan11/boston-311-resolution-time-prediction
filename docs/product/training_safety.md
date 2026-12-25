# Training authorization on the integration branch

**Operational training and promotion are locked.** The current project has no independently verified pair of historical development inputs and matching development-only operations history. A source date alone cannot establish what is in a registry or forecast log. The ordinary CLI refuses both commands before opening either store. The programmatic checks run before candidate work or approval can read the store.

## Offline rehearsal

In a development checkout with the test fixtures available, run `python -B -m b311.ops.simulate` without arguments. It generates invented cases, fits a small seeded instance of the released recipe and uses the existing bootstrap, refresh, training eligibility and rollback functions. The shipped release floor stays in force. One simulated refresh supplies insufficient mature evidence, so the correct challenger decision is to wait.

The command uses its own temporary folder. It accepts no input files, existing store, output path, study dates or delivery destination. It checks pause handling and duplicate delivery and reports only categorical outcomes. No measurements, operator approvals or production artifacts result. Earlier historical simulation records remain separate and unchanged.

## Why the test fixture can exercise the gates

The test harness explicitly supplies generated, in-memory snapshots to `training_guard.synthetic_store` before bootstrap, using a new child of its temporary workspace. The process binds that exact store instance, its original directories, the snapshot objects and a fingerprint of their frames and metadata. Selecting a snapshot by name only retrieves a previously bound object. A different process, copied store, changed frame, substituted directory or linked file cannot inherit authorization.

This exception trusts the fixture author to supply only invented inputs. It prevents accidental use of an ordinary store. It cannot certify the origin of arbitrary data supplied by code running in the same process. Never pass operational inputs to the fixture constructor. No file marker, command argument, environment variable or job trigger confers permission.

Any future historical route needs a separate review of approved source and store provenance before opening records. It must bind the exact snapshot versions, permitted cohort, matching observation history, verified activation intervals and filing display policy. A replay or a synthetic pass does not establish these facts or authorize a release.
