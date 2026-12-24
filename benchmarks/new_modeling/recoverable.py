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
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from benchmarks.new_modeling.common import SmallGroupFound, number, write
from benchmarks.request_signals.report_fields import MARKERS, SMALL, WITHHELD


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
        positions = np.asarray(positions, dtype="int64")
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


# ---------------------------------------------------------------------------
# Writing tables that give nothing small away, alone or together
# ---------------------------------------------------------------------------

def safe_together(answers: Dict[str, np.ndarray], order: Optional[Sequence[str]] = None) -> Dict[str, float]:
    """The shares of one group of requests that may be written side by side. The others come back missing.

    Shares of one group can be subtracted. "Closed by twice the time" minus "closed by the time" is the share closed in
    between, and that may be three requests though neither share is small. Taken in ``order``, a share is kept only if it
    is safe by itself and if every difference with a share already kept (one inside the other, the two apart, or the two
    covering everyone) describes nobody or at least 11 requests.
    """
    ok = lambda k: k == 0 or k >= SMALL
    kept, out = {}, {name: np.nan for name in answers}
    for name in (order or list(answers)):
        a = np.asarray(answers[name], dtype=bool)
        n = len(a)
        if n < SMALL or not (ok(int(a.sum())) and ok(int(n - a.sum()))):
            continue
        fine = True
        for b in kept.values():
            only_a, only_b, both, neither = int((a & ~b).sum()), int((b & ~a).sum()), int((a & b).sum()), int((~a & ~b).sum())
            if only_a == 0:
                fine &= ok(only_b)
            if only_b == 0:
                fine &= ok(only_a)
            if both == 0:
                fine &= ok(neither)
            if neither == 0:
                fine &= ok(both)
        if fine:
            kept[name], out[name] = a, float(a.mean())
    return out


def safe_split(counts: Dict[str, int], n: int) -> Dict[str, float]:
    """The shares of a group that is split into parts, with their numerators in helper columns, so that no small part can be worked out.

    The parts add up to the whole. If the small ones alone were left out, one minus the others would give them back. So further
    parts are left out with them, the smallest first, until those left out are at least two and hold at least 11 requests.
    """
    if sum(counts.values()) != n:
        raise ValueError("the parts of a split have to add up to the whole")
    hidden = {name for name, k in counts.items() if 1 <= k < SMALL}
    while hidden and (len(hidden) < 2 or sum(counts[name] for name in hidden) < SMALL):
        others = [name for name, k in counts.items() if name not in hidden and k > 0]
        if not others:
            break
        hidden.add(min(others, key=lambda name: counts[name]))
    out: Dict[str, float] = {}
    for name, k in counts.items():
        shown = name not in hidden and n >= SMALL
        out[name] = k / n if shown else np.nan
        out[f"_{name}"] = k if shown else np.nan
    return out


def with_shares(row: Dict, part: pd.DataFrame, names: Dict[str, str], order: Sequence[str]) -> Dict:
    """A table row with the shares of ``part`` that may stand side by side. ``names`` maps a column of ``part`` to its published name."""
    shares = safe_together({column: part[column].to_numpy() for column in names}, order)
    for column, published in names.items():
        row[published] = shares[column]
        row[f"_{published}"] = int(part[column].sum()) if not np.isnan(shares[column]) else np.nan
    return row


def hold_back_a_second(table: pd.DataFrame, columns: Sequence[str], count_column: str, within: Sequence[str]) -> pd.DataFrame:
    """Where the rows of a group add up to a total that another table gives, and one row's share is held back alone, hold back another one with it."""
    out = table.copy()
    for _, index in ([(None, out.index)] if not within else [(key, part.index) for key, part in out.groupby(list(within), sort=False)]):
        for column in columns:
            missing = out.loc[index, column].isna() & (number(out.loc[index, count_column]).fillna(1) > 0)
            others = number(out.loc[index, count_column])[~missing]
            if int(missing.sum()) == 1 and len(others):
                out.loc[others.idxmin(), [column, f"_{column}"]] = np.nan
    return out


def publish(table: pd.DataFrame, folder: Path, name: str, groups: Groups, count_column: str, questions: Optional[Dict[str, str]] = None, within: Optional[Sequence[str]] = None,
            derive=None) -> pd.DataFrame:
    """Write a table so that nothing small can be worked out from it and the tables written before it. Column ``_group`` numbers the group of each row.

    Tables are published in order, and the later one gives way: where it and an earlier table give a small group away, the share
    (or the count) of its smallest group that takes part is held back, and with it a second one where the rows add up to a known
    total (``within`` names the columns that say which rows do).
    """
    table = table.copy()
    for _ in range(30):
        written = write(table, folder, name, derive=derive)
        groups.as_written(written, table["_group"].tolist(), count_column, questions)
        own = set(int(g) for g in table["_group"])
        trouble = [p for p in groups.problems() if own & {p.whole, *p.parts}]
        if not trouble:
            return written
        first = trouble[0]
        row = table["_group"] == min(own & {first.whole, *first.parts}, key=groups.size)
        if first.question is None:
            table[count_column] = table[count_column].astype("object")
            table.loc[row, count_column] = WITHHELD
        else:
            column = questions[first.question]
            table.loc[row, [column, f"_{column}"]] = np.nan
            if within is not None:
                table = hold_back_a_second(table, [column], count_column, within)
    raise SmallGroupFound(f"{name}: what it gives away beside the other tables could not be settled")
