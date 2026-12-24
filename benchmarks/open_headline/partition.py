"""Aggregate-only interface between protected records and O2 estimates."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .replay import WEEKS, Windows, require

SMALL = 11
UNKNOWN = -1
# Fixed order. Agreement, both threshold decisions, common support and every
# paired contribution are functions of the known prefix. A failed split
# seals all remaining fields, including any later clock sensitivity.
ORDER = ("included", "covered", "week", "reviewed", "survived", "simple", "common", "earlier", "earlier_simple")


@dataclass(frozen=True)
class Cell:
    size: int
    included: int = UNKNOWN
    covered: int = UNKNOWN
    week: int = UNKNOWN
    reviewed: int = UNKNOWN
    survived: int = UNKNOWN
    simple: int = UNKNOWN
    common: int = UNKNOWN
    earlier: int = UNKNOWN
    earlier_simple: int = UNKNOWN


def columns(obs: Windows):
    obs.validate()
    return (obs.day >= 0, obs.reviewed > 0, obs.week, obs.reviewed, obs.y, obs.baseline,
            (obs.reviewed > 0) & (obs.early_reviewed > 0), obs.early_reviewed, obs.early_baseline)


def prior_ids(n, masks):
    """One initial class per joint membership of previously released cells."""
    mask_list = list(masks)
    require(mask_list and all(m.dtype == bool and m.shape == (n,) for m in mask_list), "Invalid previous cohort")
    codes = np.packbits(np.column_stack(mask_list), axis=1)
    return np.unique(codes, axis=0, return_inverse=True)[1].reshape(-1)


def _walk(rows, fields, prefix=()):
    depth = len(prefix)
    if len(rows) < SMALL or depth == len(fields) or (depth == 1 and not prefix[0]) or (
            depth == 3 and not prefix[1]) or (depth == 7 and not prefix[6]):
        yield rows, prefix
        return
    current = fields[depth][rows]
    groups, counts = np.unique(current, return_counts=True)
    if np.any(counts < SMALL):
        # No part of this split is retained, not even the larger children.
        yield rows, prefix
        return
    for value in groups:
        yield from _walk(rows[current == value], fields, prefix + (int(value),))


def _audit_partition(obs, previous, pieces):
    """Independent check on the raw side of the boundary.

    A published calculation can only distinguish cells from this list. Every
    new countable intersection and complement must be a union of entire cells.
    Small pre-existing intersections become indistinguishable all-unknown
    contributions with upper mass 11, even when they are outside the window.
    """
    n = len(obs.day)
    covered = np.zeros(n, bool)
    expected = columns(obs)
    quotient = []
    for rows, prefix in pieces:
        require(rows.ndim == 1 and len(rows) > 0 and len(np.unique(rows)) == len(rows)
                and (rows >= 0).all() and (rows < n).all() and not covered[rows].any(), "Partition membership failed")
        covered[rows] = True
        require(len(np.unique(previous[rows])) == 1 and len(prefix) <= len(expected), "Prior membership was crossed")
        if len(rows) < SMALL:
            require(not prefix, "An earlier small group cannot carry a new decision")
        for value, field in zip(prefix, expected):
            require(np.all(field[rows] == value), "A contribution varied within a block")
        if prefix and prefix[0] == 0:
            continue
        quotient.append(Cell(max(SMALL, len(rows)), *prefix))
    require(covered.all(), "Incomplete disclosure partition")
    return tuple(quotient)


def protected_cells(obs, masks):
    """The reporting layer gets no request positions or unsplit private labels."""
    fields = columns(obs)
    previous = prior_ids(len(obs.day), masks)
    order = np.argsort(previous, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(previous[order])) + 1)
    return _audit_partition(obs, previous, (piece for group in groups for piece in _walk(group, fields)))


def verify(cells):
    """Reject an unclassified group, an unknown followed by a disclosed value, or a malformed prefix."""
    require(cells, "Missing comparison population")
    for c in cells:
        require(type(c) is Cell and type(c.size) is int and c.size >= SMALL, "Unsafe terminal block")
        seen_unknown = False
        for name in ORDER:
            value = getattr(c, name)
            require(type(value) is int, "Noninteger block")
            if value == UNKNOWN:
                seen_unknown = True
                continue
            require(not seen_unknown, "Refined opaque group")
            if name == "week":
                require(value in range(WEEKS), "Unknown time block")
            elif name in ("included", "covered", "survived", "common"):
                require(value in (0, 1), "Unknown binary code")
            else:
                require(value in (1, 2, 3), "Invalid expressed decision")
        require(c.included != 0 and not (c.covered == 0 and c.reviewed != UNKNOWN)
                and not (c.common == 0 and c.earlier != UNKNOWN), "Unsupported contribution")
