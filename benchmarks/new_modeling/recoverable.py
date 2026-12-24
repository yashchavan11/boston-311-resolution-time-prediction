"""What can be worked out about a small group by subtracting one published table from another.

The rule engine (``benchmarks/request_signals/report_fields.py``) looks at one table at a time. Two tables that are each
safe can still give a small group away together: one says that 73 requests were given some words, the other that 71 of
them stood in one group, and so two stood in the other, whose count was held back.

A study registers every group it publishes a count for: which requests are in it, and which yes/no answers are published
as shares of it. After the tables are written, ``problems`` compares them. For every group B and every table T it takes
the groups of T that lie inside B, removes them from B, and looks at what is left. If one to ten requests are left, or if
one to ten of those left answered yes (or no) to a question that both tables publish, a reader can work that out.

What it does not do. It compares one group with one table at a time, not every combination of three tables. And it only
sees groups that are registered, so a study says in its tests which of its tables are covered.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from benchmarks.request_signals.report_fields import MARKERS, SMALL


@dataclass
class Group:
    table: str
    name: str
    members: np.ndarray                                                    # yes/no over the whole population
    answers: Dict[str, np.ndarray] = field(default_factory=dict)           # question -> yes/no over the whole population
    count_shown: bool = False
    answers_shown: frozenset = frozenset()


@dataclass(frozen=True)
class Problem:
    """A small remainder a reader could work out: the group, what is subtracted from it, and the question it shows in (None if it is the number of requests itself)."""

    whole: int
    parts: Tuple[int, ...]
    question: Optional[str]
    text: str

    def __str__(self) -> str:
        return self.text


def _is_shown(value) -> bool:
    if value is None or str(value) in MARKERS:
        return False
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return bool(np.isfinite(number)) if not pd.isna(number) else False


class Groups:
    """The groups of one study, all drawn from one population of ``n`` requests known by their position."""

    def __init__(self, n: int):
        self.n, self.items = int(n), []

    def add(self, table: str, name: str, positions, answers: Optional[Dict[str, np.ndarray]] = None) -> int:
        """Register a group by the positions of its requests. ``answers`` gives each question's yes/no in the same order. Returns the group's number."""
        positions = np.asarray(positions)
        members = np.zeros(self.n, dtype=bool)
        members[positions] = True
        if int(members.sum()) != len(positions):
            raise ValueError(f"{table}, {name}: a request is in the group twice")
        full = {}
        for question, values in (answers or {}).items():
            line = np.zeros(self.n, dtype=bool)
            line[positions] = np.asarray(values, dtype=bool)
            full[question] = line
        self.items.append(Group(table, name, members, full))
        return len(self.items) - 1

    def as_written(self, written: pd.DataFrame, numbers, count_column: str, columns: Optional[Dict[str, str]] = None) -> None:
        """Take from the written table what a reader can see. ``numbers`` are the groups of its rows, in order; ``columns`` maps a question to its column."""
        if len(written) != len(numbers):
            raise ValueError("one group is needed for every row that was written")
        for position, number in enumerate(numbers):
            row = written.iloc[position]
            group = self.items[int(number)]
            group.count_shown = _is_shown(row[count_column])
            group.answers_shown = frozenset(q for q, column in (columns or {}).items() if q in group.answers and _is_shown(row[column]))

    def size(self, number: int) -> int:
        return int(self.items[number].members.sum())

    def problems(self) -> List[Problem]:
        """Every small remainder a reader could work out. Empty if there is none. The words never say how small."""
        found: Dict[str, Problem] = {}
        number_of = {id(g): i for i, g in enumerate(self.items)}
        shown = [g for g in self.items if g.count_shown and g.members.any()]
        tables = sorted({g.table for g in shown})
        small = lambda k: 1 <= k < SMALL
        for whole in shown:
            for table in tables:
                inside = [g for g in shown if g is not whole and g.table == table and not (g.members & ~whole.members).any()]
                inside.sort(key=lambda g: -int(g.members.sum()))
                candidates = [[g] for g in inside]                         # one group at a time, and all that fit side by side
                together, covered = [], np.zeros(self.n, dtype=bool)
                for g in inside:
                    if not (g.members & covered).any():
                        together.append(g)
                        covered |= g.members
                if len(together) > 1:
                    candidates.append(together)
                for parts in candidates:
                    left = whole.members & ~np.logical_or.reduce([g.members for g in parts])
                    what = f"{whole.table} [{whole.name}] minus {table} [{'; '.join(g.name for g in parts[:3])}{'; ...' if len(parts) > 3 else ''}]"
                    note = lambda question, text: found.setdefault(text, Problem(number_of[id(whole)], tuple(number_of[id(g)] for g in parts), question, text))
                    if small(int(left.sum())):
                        note(None, f"{what}: under {SMALL} requests are left")
                        continue
                    if not left.any():
                        continue
                    for question in whole.answers_shown.intersection(*(g.answers_shown for g in parts)):
                        yes = int((left & whole.answers[question]).sum())
                        if small(yes) or small(int(left.sum()) - yes):
                            note(question, f"{what}: of those left, under {SMALL} on one side of '{question}'")
        return [found[text] for text in sorted(found)]
