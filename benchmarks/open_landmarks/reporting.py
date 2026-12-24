"""O1 aggregate-only reporting with joint membership and outcome safeguards."""
from __future__ import annotations

import numpy as np
import pandas as pd

from benchmarks.open_landmarks.replay import AGES, LONG, SEED, Observations, phrase, require, value
from benchmarks.request_signals import report_fields as rf
from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, SETTING, Table, count, share, stat

MIN_JUDGED, MIN_WEEKS, DRAWS = 500, 8, 4000
BANDS = ("assigned", "still_open", "unsupported_or_held", "unusually_long", "limited_history",
         "comparison_only", "weekly_sentence")


def _stats(*columns: str, group: str = "requests") -> dict:
    return {c: stat(group) for c in columns}


# These are aggregate statistics, including endpoints of repeated samples of
# whole filing weeks. No individual request quantile or service is reported.
TABLES = {
    "coverage": Table({"age": KEY, "stage": KEY, "requests": COUNT}),
    "loss": Table({
        "age": KEY, "requests": COUNT, "weeks": OTHER,
        **_stats("probability_brier", "sentence_brier", "uncapped_rounding_brier",
                 "sentence_minus_probability", "difference_low", "difference_high",
                 "probability_optimism", "sentence_optimism", "optimism_low", "optimism_high"),
    }),
    "sentences": Table({
        "age": KEY, "sentence": KEY, "requests": COUNT, "weeks": OTHER,
        "_closed": count(part_of="requests"), "observed": share("requests", k="_closed"),
        **_stats("observed_low", "observed_high"), "point_check": KEY, "interval_check": KEY,
    }),
    "unusual": Table({
        "age": KEY, "requests": COUNT, "weeks": OTHER,
        **_stats("hidden_probability_optimism", "optimism_low", "optimism_high"),
    }),
    "pause": Table({
        "age": KEY, "weeks": OTHER, "_open": COUNT, "_shown": COUNT, "_kept": COUNT,
        "paused": count(part_of="_open"), "lost_coverage": share("_open", k="paused"),
        "_closed": count(part_of="paused"), "observed": share("paused", k="_closed"),
        **_stats("observed_low", "observed_high", group="paused"),
        "retained_sentence_brier": stat("_kept"), "random_withdrawal_expected_brier": stat("_shown"),
        "decision": KEY,
    }),
    "headlines": Table({
        "age": KEY, "issued": COUNT, "judged": count(part_of="issued"), "_matched": count(part_of="judged"),
        "judged_share": share("issued", k="judged"), "agreement": share("judged", k="_matched"),
        **_stats("agreement_low", "agreement_high", group="judged"), "weeks": OTHER,
    }),
    "provenance": Table({
        "study": KEY, "plan": KEY, "reference": KEY, "contract": KEY, "method": KEY,
        "snapshot": KEY, "build": KEY, "input_sha256": KEY, "study_sha256": KEY,
        "python": OTHER, "numpy": OTHER, "pandas": OTHER, "pyarrow": OTHER,
        "started_at_utc": OTHER, "elapsed_seconds": OTHER, "seed": SETTING, "draws": SETTING,
    }),
}


class Partition:
    """Reserve a disclosure only if every resulting membership atom stays safe.

    This covers any sum, subtraction or intersection of the counts in these
    tables. A published binary answer is reserved as another split. An omitted
    row never leaves a tiny residual that can be derived from a parent total.
    Counts in different age groups concern disjoint filings.
    """

    def __init__(self, n: int):
        self.atom = np.zeros(n, dtype="int64")

    def claim(self, *splits: np.ndarray) -> bool:
        candidate = self.atom
        for split in splits:
            require(split.dtype == bool and split.shape == candidate.shape, "report group membership")
            _, candidate, n = np.unique(2 * candidate + split, return_inverse=True, return_counts=True)
            if (n < rf.SMALL).any():
                return False
        self.atom = candidate
        return True


def word_band(index: int) -> tuple[float, float]:
    """Check what a resident would infer, with no age ceiling on observations."""
    require(0 <= index <= 9, "unknown sentence")
    return max(0, 2 * index - 1) / 20.0, (2 * index + 1) / 20.0


def agreement(index: int, observed: float, lo: float, hi: float) -> tuple[str, str]:
    lower, upper = word_band(index)
    require(0 <= observed <= 1 and 0 <= lo <= hi <= 1, "frequency interval")
    point = "too high" if observed < lower else "too low" if observed >= upper else "inside"
    band = ("too high" if hi < lower else "too low" if lo >= upper
            else "inside" if lo >= lower and hi < upper else "overlaps")
    return point, band


def judgeable(week: np.ndarray) -> bool:
    return len(week) >= MIN_JUDGED and len(np.unique(week)) >= MIN_WEEKS


def interval(week: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """Paired interval on a mean or a difference, resampling whole filing weeks."""
    require(week.shape == values.shape and week.ndim == 1 and judgeable(week)
            and np.isfinite(values).all(), "insufficient weekly evidence")
    _, code = np.unique(week, return_inverse=True)
    n = np.bincount(code)
    total = np.bincount(code, weights=values.astype(float))
    draws = np.random.default_rng(SEED).integers(0, len(n), size=(DRAWS, len(n)))
    # Repeating a week does not create additional distinct requests.
    selected = np.zeros((DRAWS, len(n)), dtype=bool)
    selected[np.arange(DRAWS)[:, None], draws] = True
    require(((selected * n).sum(axis=1) >= rf.SMALL).all(), "insufficient distinct requests in resample")
    estimates = total[draws].sum(axis=1) / n[draws].sum(axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def _numeric_evidence(obs: Observations, panel: np.ndarray, age: str, publish_uncapped: bool) -> dict:
    y = obs.outcome[panel].astype(float)
    weeks = obs.weeks[panel]
    exact = obs.raw[panel]
    worded, nearest = value(obs.wording[panel]), value(obs.nearest[panel])
    raw_loss = (exact - y) ** 2
    word_loss = (worded - y) ** 2
    difference = word_loss - raw_loss
    low, high = interval(weeks, difference)
    gap_low, gap_high = interval(weeks, worded - y)
    return {
        "age": age, "requests": len(y), "weeks": len(np.unique(weeks)),
        "probability_brier": raw_loss.mean(), "sentence_brier": word_loss.mean(),
        "uncapped_rounding_brier": ((nearest - y) ** 2).mean() if publish_uncapped else np.nan,
        "sentence_minus_probability": difference.mean(),
        "difference_low": low, "difference_high": high, "probability_optimism": (exact - y).mean(),
        "sentence_optimism": (worded - y).mean(), "optimism_low": gap_low, "optimism_high": gap_high,
    }


def _pause(obs: Observations, opened: np.ndarray, shown: np.ndarray, protection: Partition) -> list[dict]:
    affected = shown & obs.paused
    kept = shown & ~affected
    n = int(affected.sum())
    if min(n, int(kept.sum())) < rf.SMALL or not protection.claim(affected, affected & obs.outcome):
        return []
    weeks, y = obs.weeks[affected], obs.outcome[affected]
    require((obs.wording[affected] == 3).all() and (obs.nearest[affected] > 3).all(), "pause scope")
    lost = n / int(opened.sum())
    lo, hi, decision = np.nan, np.nan, "insufficient"
    if judgeable(weeks):
        lo, hi = interval(weeks, y)
        outside = agreement(3, y.mean(), lo, hi)[1] in ("too high", "too low")
        decision = "shadow check only" if outside and lost <= 0.05 else "stop"

    def loss(where):
        return ((value(obs.wording[where]) - obs.outcome[where].astype(float)) ** 2).mean()

    return [{"age": LONG, "weeks": len(np.unique(weeks)), "_open": int(opened.sum()),
             "_shown": int(shown.sum()), "_kept": int(kept.sum()), "paused": n, "lost_coverage": lost,
             "_closed": int(y.sum()), "observed": y.mean(), "observed_low": lo, "observed_high": hi,
             "retained_sentence_brier": loss(kept), "random_withdrawal_expected_brier": loss(shown), "decision": decision}]


def _sentences(obs: Observations, age: str, shown: np.ndarray, protection: Partition) -> list[dict]:
    rows = []
    # Test the highest displayed frequency first. If subtraction could expose
    # a small leftover, a lower-priority row stays private in its entirety.
    for tenth in range(9, -1, -1):
        mask = shown & (obs.wording == tenth)
        weeks = obs.weeks[mask]
        if not judgeable(weeks) or not protection.claim(mask, mask & obs.outcome):
            continue
        y = obs.outcome[mask]
        lo, hi = interval(weeks, y)
        point, check = agreement(tenth, y.mean(), lo, hi)
        rows.append({"age": age, "sentence": phrase(tenth), "requests": len(y), "weeks": len(np.unique(weeks)),
                     "_closed": int(y.sum()), "observed": y.mean(), "observed_low": lo, "observed_high": hi,
                     "point_check": point, "interval_check": check})
    return rows


def _headlines(obs: Observations, age: str, group: np.ndarray, protection: Partition) -> list[dict]:
    issued = group & (obs.primary != 0)
    judged = issued & (obs.peer != 0)
    correct = judged & (obs.peer == obs.primary)
    weeks = obs.weeks[judged]
    if not judgeable(weeks) or not protection.claim(issued, judged, correct):
        return []
    lo, hi = interval(weeks, correct[judged])
    return [{"age": age, "issued": int(issued.sum()), "judged": int(judged.sum()), "_matched": int(correct.sum()),
             "judged_share": judged.sum() / issued.sum(), "agreement": correct[judged].mean(),
             "agreement_low": lo, "agreement_high": hi, "weeks": len(np.unique(weeks))}]


def build_tables(obs: Observations) -> dict[str, pd.DataFrame]:
    obs.validate()
    protection = Partition(len(obs.ages))
    rows = {name: [] for name in TABLES if name != "provenance"}
    for age, ages in AGES.items():
        group = np.isin(obs.ages, ages)
        opened = group & obs.still
        unsupported = group & (obs.rule == 3)
        weekly = group & (obs.rule == 9)
        other = opened & ~unsupported & ~weekly
        unusual = group & (obs.rule == 6)
        require(protection.claim(group, opened, unsupported, weekly, weekly & obs.outcome),
                "unsafe top-level groups")
        counts = {"assigned": group, "still_open": opened, "unsupported_or_held": unsupported, "weekly_sentence": weekly}
        separated = protection.claim(unusual)
        if separated:
            counts.update(unusually_long=unusual, limited_history=other & ~unusual)
        else:
            counts.update(comparison_only=other)
        for stage, mask in counts.items():
            rows["coverage"].append({"age": age, "stage": stage, "requests": int(mask.sum())})
        if judgeable(obs.weeks[weekly]):
            # The difference between rounded and capped Briers can otherwise
            # reveal the outcome of a rare request whose phrase was capped.
            changed = weekly & (obs.nearest != obs.wording)
            safe = protection.claim(changed, changed & obs.outcome)
            rows["loss"].append(_numeric_evidence(obs, weekly, age, safe))
        if age == LONG:
            rows["pause"].extend(_pause(obs, opened, weekly, protection))
        rows["sentences"].extend(_sentences(obs, age, weekly, protection))
        if separated and judgeable(obs.weeks[unusual]) and protection.claim(unusual & obs.outcome):
            gap = obs.raw[unusual] - obs.outcome[unusual].astype(float)
            weeks = obs.weeks[unusual]
            lo, hi = interval(weeks, gap)
            rows["unusual"].append({"age": age, "requests": len(gap), "weeks": len(np.unique(weeks)),
                                    "hidden_probability_optimism": gap.mean(), "optimism_low": lo, "optimism_high": hi})
        rows["headlines"].extend(_headlines(obs, age, group, protection))
    require(any(row["age"] == LONG for row in rows["loss"]), "insufficient primary evidence")
    return {name: pd.DataFrame(entries) for name, entries in rows.items() if entries}


def _rounded(frame: pd.DataFrame, spec: Table) -> pd.DataFrame:
    """Round only after checking exact numerators and complements."""
    out = frame.copy()
    for name, field in spec.fields.items():
        if field.kind == "share":
            out[name] = [round(float(v), min(4, max(1, len(str(int(n))) - 1)))
                         for v, n in zip(frame[name], frame[field.of])]
        elif field.kind == "stat":
            out[name] = frame[name].round(6)
    return out


def checked(name: str, table: pd.DataFrame) -> pd.DataFrame:
    """Refuse extra fields, unknown strings, invalid values or unsupported inferences."""
    require(name in TABLES, "unclassified table")
    spec = TABLES[name]
    require(table.columns.is_unique and set(table.columns) == set(spec.fields) and len(table) > 0, "unclassified fields")
    require(name != "provenance", "use provenance validation")
    allowed = {
        "age": set(AGES), "stage": set(BANDS), "sentence": {phrase(k) for k in range(10)},
        "point_check": {"too high", "too low", "inside"},
        "interval_check": {"too high", "too low", "inside", "overlaps"},
        "decision": {"insufficient", "stop", "shadow check only"},
    }
    for column, field in spec.fields.items():
        values = table[column]
        if field.kind == "key":
            require(column in allowed and values.isin(allowed[column]).all(), "unexpected response key")
            continue
        require(pd.api.types.is_numeric_dtype(values), "invalid numeric field")
        missing_ok = name == "pause" and column in ("observed_low", "observed_high")
        if missing_ok:
            require(values.isna().eq(table.decision == "insufficient").all(), "invalid pause interval")
        elif not (name == "loss" and column == "uncapped_rounding_brier"):
            require(values.notna().all(), "absent evidence")
        require(np.isfinite(values.dropna()).all(), "nonfinite evidence")
        if field.kind == "count":
            require(pd.api.types.is_integer_dtype(values) and (values >= 0).all(), "invalid cohort size")
            if field.part_of:
                require((values <= table[field.part_of]).all(), "invalid nested count")
        elif field.kind == "share":
            require(((values >= 0) & (values <= 1)).all()
                    and np.allclose(values, table[field.k] / table[field.of], rtol=0, atol=1e-12),
                    "inconsistent numerator")
    keys = ["age"] + (["stage"] if name == "coverage" else ["sentence"] if name == "sentences" else [])
    require(not table.duplicated(keys).any(), "duplicate evidence")
    if name in ("loss", "sentences", "unusual", "headlines"):
        size = table["judged"] if name == "headlines" else table["requests"]
        require((size >= MIN_JUDGED).all() and table["weeks"].between(MIN_WEEKS, 13).all(),
                "unsupported interval")
    if name == "pause":
        enough = (table.paused >= MIN_JUDGED) & (table.weeks >= MIN_WEEKS)
        require(table.age.eq(LONG).all() and np.array_equal(enough, table.decision.ne("insufficient"))
                and ((table.paused + table["_kept"]) == table["_shown"]).all(), "invalid pause comparison")
    require(not rf.check(name, table, TABLES), "unsafe aggregate")
    result = _rounded(table, spec)
    require(not rf.check(name, result, TABLES), "unsafe rounded aggregate")
    return result


def reconcile(tables: dict[str, pd.DataFrame]) -> None:
    """Every score must cover exactly the screen counted in its denominator."""
    sizes = tables["coverage"].pivot(index="age", columns="stage", values="requests").fillna(0)
    require(set(sizes.index) == set(AGES), "incomplete age coverage")
    for age, row in sizes.iterrows():
        abstained = sum(row.get(k, 0) for k in ("unusually_long", "limited_history", "comparison_only"))
        require(row.still_open <= row.assigned and row.still_open ==
                row.unsupported_or_held + row.weekly_sentence + abstained, "unbalanced screens")
    for name, frame in tables.items():
        for _, row in frame.iterrows():
            counts = sizes.loc[row.age]
            if name == "loss":
                require(row.requests == counts.weekly_sentence, "loss denominator")
            elif name == "unusual":
                require(row.requests == counts.unusually_long, "abstention denominator")
            elif name == "pause":
                require(row["_open"] == counts.still_open and row["_shown"] == counts.weekly_sentence,
                        "pause denominator")
            elif name == "headlines":
                require(row.issued == counts.still_open - counts.unsupported_or_held, "headline denominator")
    if "sentences" in tables:
        shown = tables["sentences"].groupby("age").requests.sum()
        require(all(rf.count_is_safe(n) and n >= 0 for n in sizes.weekly_sentence - shown.reindex(sizes.index, fill_value=0)),
                "unprotected missing phrases")
