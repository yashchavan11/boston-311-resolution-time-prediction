"""What kind of closure a case received.

A recorded closure is not always a completed job. The City closes cases as
duplicates, as invalid, as "noted" (acknowledged, no work order), by
handing them to another agency or by re-entering them in the new system.
The product predicts *recorded closure*, and reports which kinds of
closure a service usually gets, so the kinds have to be told apart.

Legacy system
    ``closure_reason`` is one free-text field. Staff notes follow a fixed
    system-generated opening, in one of two layouts::

        Case Closed. Closed date : <timestamp> <Class> <notes...>
        Case Closed <Class> <notes...>

    Only that fixed opening is read. The staff notes after it are never
    interpreted, stored or displayed. They are data from a public file and
    are treated strictly as such.

New system
    ``closure_reason`` is a short category. Free text lives in a separate
    ``closure_comments`` column that this project does not read.
"""

from __future__ import annotations

import re

import pandas as pd

# Canonical closure classes (shared by both systems).
RESOLVED = "resolved"              # work reported complete
NOTED = "noted"                    # acknowledged, no further action recorded
INVALID = "invalid"                # not a valid request
DUPLICATE = "duplicate"            # duplicate of another case
TRANSFERRED = "transferred"        # moved to the new system or re-entered there
REFERRED = "referred"              # handed to another agency
AUTOMATED = "scheduled_automation" # closed by a scheduling system (bulk item, mattress pickup)
UNCLASSIFIED = "unclassified"      # closed, kind not stated in a recognised form
NOT_CLOSED = "not_closed"

CLOSURE_CLASSES = [
    RESOLVED, NOTED, INVALID, DUPLICATE, TRANSFERRED, REFERRED, AUTOMATED, UNCLASSIFIED, NOT_CLOSED,
]

# Closures that say the City acted on the request or acknowledged it.
# Everything else ends the case without a statement about the work.
SUBSTANTIVE = {RESOLVED, NOTED}
ADMINISTRATIVE = {INVALID, DUPLICATE, TRANSFERRED, REFERRED, AUTOMATED, UNCLASSIFIED}

_TIMESTAMP = (
    r"(?:\w{3} \w{3} \d{2} \d{2}:\d{2}:\d{2} \w{3} \d{4}"
    r"|\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?)"
)
_OPENING = re.compile(rf"^\s*Case Closed(?:\. Closed date : {_TIMESTAMP})?\s*", re.IGNORECASE)

# Order matters: longer phrases first.
_LEGACY_TOKENS = [
    (re.compile(r"^Duplicate of Existing Case\b", re.IGNORECASE), DUPLICATE),
    (re.compile(r"^Bulk Item Automation\b", re.IGNORECASE), AUTOMATED),
    (re.compile(r"^Mattress Pickup\b", re.IGNORECASE), AUTOMATED),
    (re.compile(r"^Resubmitted as\b", re.IGNORECASE), TRANSFERRED),
    (re.compile(r"^Case Referred\b", re.IGNORECASE), REFERRED),
    (re.compile(r"^(?:Case )?Resolved\b", re.IGNORECASE), RESOLVED),
    (re.compile(r"^(?:Case )?Noted\b", re.IGNORECASE), NOTED),
    (re.compile(r"^(?:Case )?Invalid\b", re.IGNORECASE), INVALID),
]

# A legacy note that cites a new-system case number, e.g. "BCS-<generated digits>".
_NEW_SYSTEM_ID = re.compile(r"\b(BCS-\d{6,8})\b")

_NEW_SYSTEM_REASONS = {
    "resolved": RESOLVED,
    "resolved successfully": RESOLVED,
    "noted": NOTED,
    "transitioned": TRANSFERRED,
}


def classify_legacy_text(text: object) -> str:
    """Class of one legacy closure note. Unknown layouts are ``unclassified``."""
    if not isinstance(text, str) or not text.strip():
        return UNCLASSIFIED
    body = _OPENING.sub("", text, count=1)
    for pattern, label in _LEGACY_TOKENS:
        if pattern.match(body):
            return label
    return UNCLASSIFIED


def legacy_closure_classes(closure_text: pd.Series, is_closed: pd.Series) -> pd.DataFrame:
    """Vectorised classification of legacy closure notes.

    Returns two columns: ``closure_class`` and ``linked_new_case_id`` (the
    new-system case number a note cites, if any). A closed legacy case whose
    note cites a new-system case and states no substantive class is a
    transfer: the work continued under the new number.
    """
    text = closure_text.astype("string")
    body = text.str.replace(_OPENING.pattern, "", regex=True, flags=re.IGNORECASE, n=1)
    result = pd.Series(UNCLASSIFIED, index=closure_text.index, dtype="object")
    assigned = pd.Series(False, index=closure_text.index)
    for pattern, label in _LEGACY_TOKENS:
        hit = body.str.contains(pattern.pattern, regex=True, flags=re.IGNORECASE, na=False) & ~assigned
        result[hit] = label
        assigned |= hit
    linked = text.str.extract(_NEW_SYSTEM_ID.pattern)[0]
    moved = linked.notna() & result.isin([UNCLASSIFIED, DUPLICATE])
    result[moved] = TRANSFERRED
    closed = is_closed.astype(bool)
    result[~closed] = NOT_CLOSED
    linked = linked.where(closed)
    return pd.DataFrame({"closure_class": result, "linked_new_case_id": linked})


def new_system_closure_classes(closure_reason: pd.Series, is_closed: pd.Series) -> pd.Series:
    """Map the new system's closure category to the canonical classes.

    A value that is not in the known list becomes ``unclassified`` and is
    counted by the audit, so a category the City adds later is noticed.
    """
    key = closure_reason.astype("string").str.strip().str.lower()
    mapped = key.map(_NEW_SYSTEM_REASONS).astype("object")
    mapped = mapped.where(mapped.notna(), UNCLASSIFIED)
    mapped[~is_closed.astype(bool)] = NOT_CLOSED
    return mapped


def unknown_new_system_reasons(closure_reason: pd.Series) -> pd.Series:
    """Counts of closure categories that are not in the known list."""
    key = closure_reason.astype("string").str.strip()
    unknown = key[key.notna() & ~key.str.lower().isin(list(_NEW_SYSTEM_REASONS))]
    return unknown.value_counts()
