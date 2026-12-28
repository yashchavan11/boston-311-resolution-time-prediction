# Private status policy rehearsal

Someone who has already filed a report usually needs the current status and a next step. A prediction is a separate decision. This exercise asks what happens if two servers try to make the same kind of check at once or if the source becomes unreliable. It lives outside both deployed containers.

To repeat the exercise from the source root, run

```sh
python -B -m pytest -q tests/test_status_policy.py
```

[The draft](../../deploy/status/policy.py) accepts two fictional labels and one invented reply value. It cannot send requests, accept a City identifier, load a model or enable a production mode. It imports only the shared Boston clock and filing-date checks from the project. Real reference parsing and raw response interpretation live outside this draft.

An explicit check and a separate affirmative permission declaration are required. These declarations cannot establish ownership. The policy checks the claimed Boston filing day before admission and independently recomputes the actual day from the simulated filing instant. The two days and the labels must match. Protected periods, hidden or ambiguous records, unknown statuses and invalid clocks receive a single unavailable answer.

Success contains a status and a UTC observation minute. The observation uses the earlier of the issue clock and receipt time minus response age. Both freshness checks must pass independently. A closure can leave work outstanding. Direct residents to the official tracker for follow-up, including any transfer or reopening. No case facts accompany a refusal.

| Result | Suggested action |
| --- | --- |
| Open | Check the latest update in Boston's tracker before filing again. |
| Closed | Read the closing note. Confirm whether the problem remains. |
| Transferred or reopened | Check which team is handling the request now. Any previous estimate may be out of date. |
| Unavailable | Use [Boston's tracker](https://311.boston.gov/) to check directly. Do not infer whether a reference exists. |

The rehearsal withholds a prediction when the status cannot be verified. The [live guide](cloud-guide.md) uses a direct browser lookup, a visitor confirmation and a separate feature request. It does not rely on this simulated shared database. The local private computer has its own optional City connection.

## Shared accounting

The [tests](../../tests/test_status_policy.py) use separate SQLite connections to a single in-memory database. The exercise allows one pending debit, at least three seconds between starts, four starts per rolling minute, twenty per rolling hour and twenty-four overall. These are conservative simulation limits. They allocate no cloud spending or City traffic.

Charge each attempt before the simulated exchange. Never retry or refund an ambiguous outcome. A pending debit blocks the next worker until settlement. A rate refusal pauses everyone for at least the communicated delay. Missing delay uses fifteen minutes. Invalid delay or an access denial stops the exercise. Store loss, a stale heartbeat, a version mismatch, time regression or a missing acknowledgment withholds the answer. A missing row never creates a fresh budget.

## Before any separate hosted proposal

- Prove serializable transactions across workers, regions and revisions, with trusted server time, independent health evidence and a durable version watermark that cannot roll back with the counters. Test crashes and recovery without reissuing a request. The memory fixture provides no durable or distributed guarantee.
- Obtain explicit release and processing approval. Resolve City use, consent, protected dates, security and retention before integrating any transport. A wrong reference can return unexpected sensitive content before date matching. The synthetic input already assumes vetted visibility, clock, status and retry fields. A real adapter would need to verify those fields from a single bounded response and discard all other content.
- Demonstrate abuse limits, an independent stop control, cost safeguards and privacy checks across logs, traces, caches and errors. Even exact attempt times can be identifying when linked to other logs. Agree on minimum retention. Keep study records, public deployment and model decisions separate.
