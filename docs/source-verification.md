# Verify a source archive

Use the [reproduction guide](reproducing.md) for a checkout or GitHub’s **Download ZIP**. The byte-for-byte checks here apply only to archives built by [this project’s exporter](../scripts/source_archive.py). GitHub’s downloadable ZIP has its own folder prefix and metadata. It cannot pass this exact comparison.

## Build from an exact revision

Use the repository's Python environment. Choose an existing output directory outside the checkout. Supply the **complete, independently reviewed commit ID** and a fresh filename. The exporter will refuse to replace a file.

```sh
python -I -B scripts/check_project.py
python -I -B scripts/source_archive.py build ../review.zip --revision FULL_COMMIT_ID
python -I -B scripts/source_archive.py verify ../review.zip --revision FULL_COMMIT_ID
```

1. Review the exact commit and the set of changes since the previous reviewed version. Check licenses, sensitive prose, synthetic examples, diagrams and every new file. Automated pattern checks alone cannot establish safety.
2. The [project checks](../scripts/check_project.py) require regular files, exact staged bytes, explicit mapping and illustration fingerprints, approved build inputs, documentation links and project-specific safeguards. Each tracked file must match the index. An unstaged edit can therefore stop the check. Review it before changing anything. There is no requirement to clean, discard, reset or replace local work.
3. The [exporter](../scripts/source_archive.py) independently checks all captured paths and bytes against the specified current commit. It never walks a working directory to populate the ZIP. It excludes Git metadata, history, timestamps of source edits, machine paths, ignored files and untracked additions. It emits fixed ZIP metadata and a SHA-256 digest.
4. Compare the output with the expected digest through a trusted channel. The verification command reconstructs the archive, compares the entire byte stream and checks every member. [Negative tests](../tests/test_source_archive.py) include extra files, duplicate names, missing members, symlinks, edited content, comments, trailing bytes and index mismatches. A digest bundled with an untrusted archive cannot authenticate itself.

## Check an extracted copy

Use a fresh directory and a separate development environment. Run the checks before creating an environment or build outputs inside the source. The inventory in an extracted copy includes hidden directories and root files. It cannot determine independently which commit was approved. When using the project exporter, verify the unopened archive first.

```sh
python -I -B scripts/check_project.py
node --test tests/js/*.test.js
python -B -m pytest -q -p no:cacheprovider tests
python -I -B benchmarks/compare.py --verify
python -I -B benchmarks/monitor.py --verify
python -I -B benchmarks/visual_increment.py --verify
python -I -B benchmarks/visual_alarm.py
```

Use Node.js 22 or later. The Python suite skips the JavaScript wrapper when Node is missing. A successful visual simulation run checks invariants, including exact fallback without a usable image. It still reports a failed performance criterion.

## Scope of the check

An archive has no Git ancestry, no fitted production weights and no one-time evaluation evidence. It cannot restore an old revision, unlock an assessment, reproduce historical scores or remove files from a remote repository. Keep frozen evidence recoverable and check its integrity separately. [Data boundaries](data-and-privacy.md) · [Reproduction guide](reproducing.md)
