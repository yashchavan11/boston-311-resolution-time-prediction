# Recovering a publication interrupted during pointer replacement

This is the behavior of the review branch. No deployment, live drill or change to the signing mechanism follows from these tests.

## What a cold start needs

A starting service must verify a signed pointer, the archive it names, the manifest and the release floor. An archive can have the expected hash while its pointer has an invalid signature. Replacing the fallback first in that situation can temporarily remove the last bundle that a cold start could load.

The signing command prepares both pointers and checks their signatures. It keeps fingerprints for at most 16 distinct, recently signed choices, newest first, with the unsigned metadata needed to recheck them on the next run. The private receipt lives inside encrypted job state at `publication/rotation.json`. It contains no secret, signature, case, outcome or forecast. It never goes into the published directory, the model release or the operator summary.

The next signing step reconstructs each prior signature in memory under the current signing key and retains only matches. The uploader has no signing key. It relies on the trusted handoff from the signing step and the protected private state. A signing receipt establishes the identity of a prepared pointer. It cannot prove that an upload completed or that the live service accepted it.

## Rotation rules

The publisher reads the existing pointers and referenced archives before changing storage. A listed file that cannot be read, an ambiguous listing, conflicting reads of damaged bytes or a mismatched private receipt stops the run. A newly prepared choice is identified by its complete pointer, including its signature. A prior choice must also pass a clean unpack and the current service release checks.

| Starting point | First safe action |
|---|---|
| Both pointers exist and the active choice is verified | Replace the fallback while the active pointer stays available. |
| The active choice fails verification and the fallback is verified | Replace the active pointer first. Its readback must succeed before the fallback can change. |
| Both pointers exist, neither is verified and a pointer would change | Stop without writing or deleting a release asset. Request operator review. |
| Only the old active pointer exists | Write and read back the new fallback before replacing the old pointer. A legacy producer supplying only one new pointer uses that same new choice as its safety copy. |
| Only a fallback exists | Install and read back the active pointer first. |
| Both pointers are absent | Install verified archives and create the active pointer first. There is no existing cold-start guarantee to preserve. |

Archive and pointer replacements are tied to the observed asset ID. Each write is read back byte for byte. A missing receipt is expected during migration or direct publication. In that case, only a match to a freshly prepared local choice can establish the identity of an existing pointer. A signed choice left by a failed publication can be recognized on the next run even when the following day's new choices have moved on.

These checks assume a serialized writer and a trusted local handoff. Keep all writers in one queue. GitHub release assets do not support an atomic swap across multiple files. A successful upload must still be followed by startup with the real service verifier and a check that the approved active bundle is serving without a fallback, failed refresh or rollback.

## Restoring encrypted state

### A first start needs a new private release

After owner approval, use a clean, isolated runner with one serialized writer. The setup step must create the private state release and successfully read back its temporary probe. It records the new release ID locally. Finding an existing release during a retry cannot establish that the release is new. An empty listing can hide files during a storage delay.

On that same runner, `load` with `INPUT_COMMAND=start` must find the same unambiguous, empty release and empty operations and snapshot directories. Only then can `run` with `INPUT_COMMAND=start` fetch training inputs. This safeguard grants no permission to collect data, train a model or deploy a service. The runner must still meet every project approval and data restriction.

Keep the operations and snapshot paths, private destination, run ID and attempt unchanged across setup, load, command and save. Keep storage credentials out of the command step. A first save accepts the single optional start diagnostic from `save-output`. The save step may omit `INPUT_COMMAND` because the explicit first start was checked at load. A subsequent daily save in that run uses the preceding verified save as its predecessor.

For an existing release, storage setup cannot authorize a fresh bootstrap. A refresh or approved operator command uses the ordinary `load` path. If that release looks empty or its history is uncertain, stop. Preserve it for owner review of the destination, previous verified archives and recovery options. A separately approved, new destination is needed for a genuine first start if the original destination cannot be used. Never delete or recreate an existing release to get past this check, construct a receipt by hand, or use bootstrap to replace a lost registry.

### Every save needs its own verified predecessor

The run-local `loaded-state.txt` receipt is outside both archived directories. It records the phase, release ID and the newest restored state's name, asset ID and size. Its checksum binds these fields to the destination, run, attempt and local directories. It detects accidental changes. Trust still depends on the isolated runner and the protected workflow. A receipt carries no credential, repository name or case data. A legacy plain filename or blank file cannot authorize a save. Existing encrypted archives need no receipt migration.

The loader compares the release metadata with the asset listing before and after restore. The saver checks the receipt and storage again before packaging, before uploading and before cleanup. A missing or corrupt receipt, duplicate tag, replaced predecessor, interrupted reload, inconsistent listings or another run advancing the state blocks progression. If the upload already completed, retain the recovery options and investigate the newly listed asset before retrying. The checks cannot turn storage with delayed listings into an atomic transaction. Keep every writer in the same queue.

### Verification before cleanup

Before pruning, the job computes a retention plan and omits expired files from the new archive. It keeps all previous local and remote recovery options while it verifies the upload. The job then downloads the encrypted state into a fresh temporary directory, checks its digest, decrypts that returned copy and checks the compressed archive's original digest. It extracts into empty directories, compares the expected files byte for byte by hash, and loads the current and any previous bundle against the recorded manifest hash and bundle ID. It also verifies the release sequence and checks that the local retention plan has not changed.

Only a successful restore allows cleanup. The saved-state result includes `restore_verified`. This operation never activates a model or advances its serving time.

## When a run stops

1. Preserve the private state, both pointer versions and all older recovery options. A failed upload or readback can still leave a newly listed asset.
2. Establish which active or fallback publication a clean service could verify under the current policy. Check the latest approved release and current service identity separately. Never assume a healthy response proves the new release loaded.
3. For an ambiguous rotation, obtain owner review of the private signing record and the last verified publication. Never invent a receipt, delete the remaining pointer or copy the signing key into the uploader.
4. For an unreadable newest state, the ordinary loader stops. Have the owner review recovery from an earlier encrypted state in isolation before any write. Never silently roll the registry or stored forecasts back to an older version.

## Offline evidence

The synthetic tests in `tests/test_rotation_recovery.py` interrupt each storage call with a rejected active signature and an intact fallback. They also exercise retained signing evidence across a new runner, a failed upload followed by a later refresh, an unverified direct publication, expired signing evidence, changed bytes, failed decryption and incomplete extraction. `tests/test_failed_publication.py` covers migration from a single-pointer release, rollback and policy holds. `tests/test_private_state.py` exercises GPG round trips on invented bundles. Use an isolated test home for GPG. These checks require no live service, resident data or operational credentials.
