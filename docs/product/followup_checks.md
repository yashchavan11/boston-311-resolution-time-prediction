# The January 30-day check

**Current status.** The check remains locked. No result has been approved. The original evaluation, its stored forecasts, the released recipe, the 30-day development-only label and the Illegal Graffiti restriction remain in place. Use this procedure in place of the earlier command that implicitly selected the latest snapshot.

## Decision fixed before the outcomes

The [evaluation plan, section 2](evaluation_plan.md) and the [original write-up](final_evaluation.md) specify one check, no earlier than **January 20, 2027 in Boston**. Use original openings from November 23 through December 20 inclusive. December 21 at 00:00 Boston time is the exclusive upper bound, even when a later file makes additional cases mature. The forecast must be the stored 30-day probability of the released model.

“Answered” refers to the original stored support status. The check retains the cohort that decision was written for. The later service restriction still applies to residents. The outcome uses the existing definition in `b311.target`. Resolved, noted and unclassified closures within 30 elapsed days count. Transfers and the other competing events count as no closure. An event at the observation cutoff is unobserved. A case still open at 30 days counts as no closure. The event records what the City entered and cannot establish whether work was done.

The registered rule is

\[
\left|\operatorname{mean}(p_{30}) - \frac{\text{eligible recorded closures}}{\text{originally answered requests}}\right| \le 0.05.
\]

Both boundaries are inclusive. The test uses the unrounded stored probabilities. No other horizon, challenger, service-level decision or prospective comparison is scored. A completed result outside tolerance removes the 30-day figure after release review. A completed result within tolerance removes its development-only label after that same review. An interrupted run provides no basis to change the policy.

## Safe checks

Run the metadata check first on the original evaluation PC.

```powershell
python benchmarks/new_system/thirty_day_check.py --status
```

With no arguments the command also checks status only. It first checks the pinned digest of the original completion log and the exact start and completion sequence. It checks for an existing attempt or published receipt and compares the current clock with the Boston due date. It never opens a forecast, case file, approval document or matching key.

The following checks use invented data and temporary files. They do not exercise a live invocation.

```powershell
python benchmarks/new_system/thirty_day_check.py --rehearse
python -m pytest -q tests/test_followup.py tests/test_final_evaluation.py
```

## Before any real execution

1. Check the original machine and its private checkpoint for an existing attempt, including a failed or interrupted one. Resolve any discrepancy with the owner. Keep the original log, data files, forecasts and matching material intact. Never run a second evaluation from another checkout or computer.
2. Obtain explicit owner approval for the exact permitted inputs and **one** execution. This code has no collection step. It requires already authorized, verified local normalized builds. Never access a resident feed, use the prospective archive as a substitute, rebuild from raw files, create a key, or reconstruct the old forecasts. If a permitted, fresh normalized input is unavailable, leave the label in place and seek review before any acquisition.
3. Have the owner review provenance, the clock interpretation and immutable hashes. Only after the due date, place the private approval in the owner-only directory `~/.b311/followup-2027-01-20/` on the original PC. It must be outside Git, on local storage, protected by the owner's OS account. All worktrees of that account use the same directory. It must contain no prior attempt. The code never creates a substitute directory.
4. The approval is a UTF-8 JSON object named `approval.json`. The schema is closed. Include only the fields below, without case information or key material.

| Field | Required value |
|---|---|
| `purpose` | `stored-30-day-check-2027-01-20-v1` |
| `approved_by` | `Yash`, after explicit approval |
| `approved_at_utc` | UTC in `YYYY-MM-DDTHH:MM:SSZ` form, after retrieval of the later file |
| `frozen_log_sha256` | The unchanged completion-log digest, using the existing text normalization |
| `original` | The verified normalized build that matches the frozen snapshot identity, content hash, records hash and observation cutoff |
| `later` | The authorized subsequent normalized build whose actual City publication, retrieval and observation cutoff all meet the Boston date gate |

Both build references use exactly five fields. `snapshot` names the existing snapshot directory, `build` names its existing normalized directory, and `manifest_sha256`, `report_sha256` and `parquet_sha256` bind the exact bytes of the snapshot manifest, build report and normalized table. The manifest and report must agree on provenance and clock checks. The operator must verify the pairing before approving file hashes. A digest checks identity of bytes and does not authenticate a person.

Only an authorized operator may explicitly supply `--approved-plan-sha256` with the independently reviewed SHA-256 of the exact approval bytes. There is no implicit latest file, automatic start, rerun option or scheduled invocation. The flag conveys the authorized plan to the process. Its presence alone cannot grant permission.

## Identity, scope and failures

After preflight the command verifies the original completion hashes. File identity checks may stream bytes without decoding rows. The original private matching key is only read for a claimed attempt. The executable never creates, changes or prints it.

1. Read only the original opening time and existing case key of new-system openings in the reserved interval. Match the entire original forecast key index one to one, in memory. This catches a wrong key or a missing original identity before selecting a cohort.
2. Select the fixed opening interval using those original times and the frozen support flag. Check the later opening times by the original identities alone. An absent case, duplicate or revised opening stops the attempt. Later additions cannot enter.
3. Project the released model's stored 30-day probability and only the necessary closure fields for these originally supported requests. Validate dates and classes. Remove all identity fields before calling the label code. Only the later build supplies outcomes. No shorter horizon receives a label. The two December days outside the fixed interval and every winter-study opening stay excluded.
4. Block incomplete or unsafe aggregates, including small nonzero selection complements. Keep only aggregate decision evidence and timing and integrity metadata in the dedicated private directory. No new per-request output is written.

The exclusive `started.json` claim is made before matching. At most one `terminal.json` follows it. A failed terminal contains a fixed status and no measurements. An existing public result, either private file, an unreadable record or a crash blocks automatic retry. Preserve all evidence and escalate to the owner. The lock is local to the original account, so operational control over the single authorized machine is essential.

## Release review

The command leaves the result private. A second reviewer must verify the original decision, approved provenance, safe cells, aggregate arithmetic and complete record chain. Only with owner authorization may a reviewed completed aggregate be copied to `reports/final_evaluation/thirty_day_check.json` and its normalized text digest pinned as `REVIEWED_RECEIPT_SHA256` in `b311/followup.py` in the same release review. A bare pass flag, a file with extra fields, a different source, inconsistent times, malformed data or an unreviewed digest cannot remove the restriction.

Regenerating the release floor, merging and deploying require their own applicable approvals. Keep the original evaluation files and their frozen digests unchanged. Verify the resulting policy on a synthetic service first, including Illegal Graffiti and both outcomes of the 30-day rule. No production change follows from running a test.
