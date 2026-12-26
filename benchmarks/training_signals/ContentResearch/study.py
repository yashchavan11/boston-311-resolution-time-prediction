"""Expanding chronological fits, common query panels and paired aggregate scores."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t

import settings as cfg
from generator import check, generate, incidence, labels, stream, visible
from hazards import count_curve, fit_internal, fit_public, shuffled


def training_rows(days, cutoff):
    # An entire day must be mature before any filing from it can contribute.
    return np.flatnonzero(days < cutoff - cfg.MATURITY)


def test_rows(days, anchor):
    return np.flatnonzero((days >= anchor) & (days < anchor + cfg.BLOCK))


class PastTeachers:
    """Record only predictions issued to later blocks. Never substitute in-sample fits."""

    def __init__(self, days):
        self.days = days
        self.at = np.full(len(days), -1)
        self.structure = np.full((len(days), len(cfg.HORIZONS), 3), np.nan)
        self.both = np.full_like(self.structure, np.nan)

    def add(self, anchor, prior, query, structured, internal):
        check(len(prior) and len(query) and self.days[prior].max() + cfg.MATURITY < anchor,
              "Teacher saw an immature filing")
        check(np.array_equal(query, test_rows(self.days, anchor)) and (self.at[query] == -1).all(),
              "Teacher assignment is incomplete or duplicated")
        check(structured.shape == internal.shape == self.structure[query].shape, "Misaligned teacher predictions")
        incidence(structured)
        incidence(internal)
        self.at[query] = anchor
        self.structure[query] = structured
        self.both[query] = internal

    def read(self, prior, cutoff):
        check(len(prior) and (self.days[prior] + cfg.MATURITY < cutoff).all(), "Immature student target")
        days, issued = self.days[prior], self.at[prior]
        eligible = days >= cfg.FIRST_TEACHER
        check((issued[~eligible] == -1).all() and (issued[eligible] >= cfg.FIRST_TEACHER).all()
              and (issued[eligible] <= days[eligible]).all()
              and (days[eligible] < issued[eligible] + cfg.BLOCK).all(), "Missing out-of-fold prediction")
        return self.structure[prior], self.both[prior], eligible


@dataclass(frozen=True)
class Panel:
    rows: np.ndarray
    curves: dict[str, np.ndarray]


def daily_count(data, rows):
    x = data.context
    curve = np.full((len(rows), len(cfg.HORIZONS)), np.nan)
    for today in np.unique(x.day[rows]):
        selected = x.day[rows] == today
        end = today - cfg.MATURITY
        history = (x.day < end) & (x.day >= end - cfg.COUNT_LOOKBACK)
        check(history.sum() == cfg.COUNT_LOOKBACK * cfg.PER_DAY, "Incomplete count history")
        curve[selected] = count_curve(x.cell[history], data.events[history], x.cell[rows[selected]])
    return curve


def forecast(data, seed, through=cfg.DAYS):
    """The evaluator's latent variables, true hazards and outcome probabilities are absent."""
    check(through in range(cfg.FIRST_TEST + cfg.BLOCK, cfg.DAYS + 1, cfg.BLOCK), "Invalid evaluation block")
    x = data.context
    view = visible(x, data.material)
    teachers = PastTeachers(x.day)
    draws = stream(seed, 10)
    indices = []
    parts = {arm: [] for arm in cfg.ARMS}
    for anchor in range(cfg.FIRST_TEACHER, through, cfg.BLOCK):
        train = training_rows(x.day, anchor)
        query = test_rows(x.day, anchor)
        cells, at_filing, events = x.cell[train], view.take(train), data.events[train]
        later, observed = x.cell[query], view.take(query)
        base = fit_public(cells, events)
        full = fit_internal("both", cells, at_filing, events)
        hard = base.predict(later)
        rich = full.predict(later, observed, hard)
        teachers.add(anchor, train, query, hard, rich)
        if anchor < cfg.FIRST_TEST:
            continue

        curves = {"structure": hard, "both": rich}
        for arm in ("flags", "tokens", "pixels"):
            trained = fit_internal(arm, cells, at_filing, events)
            curves[arm] = trained.predict(later, observed, hard)
        curves["shuffled"] = full.predict(later, shuffled(later, observed, draws), hard)
        structured_q, both_q, eligible = teachers.read(train, anchor)
        for arm, soft in (("student_structure", structured_q), ("student_both", both_q)):
            student = fit_public(cells, events, soft, eligible)
            curves[arm] = student.predict(later)

        count = daily_count(data, query)
        indices.append(query)
        parts["count"].append(count)
        for arm, hazards in curves.items():
            combined = (1 - cfg.BLEND_WEIGHT) * count + cfg.BLEND_WEIGHT * incidence(hazards)
            parts[arm].append(combined)

    panel = Panel(np.concatenate(indices), {arm: np.concatenate(rows) for arm, rows in parts.items()})
    expected = np.flatnonzero((x.day >= cfg.FIRST_TEST) & (x.day < through))
    check(np.array_equal(panel.rows, expected), "Missing or duplicated opportunity")
    return panel


def _validate_curve(values, shape):
    check(values.shape == shape and np.isfinite(values).all() and (values >= 0).all()
          and (values <= 1 + 1e-12).all() and (np.diff(values, axis=1) >= -1e-12).all(), "Invalid curve")


def score_panel(truth, latent, curves):
    """Score each request equally, then each deadline equally within a request."""
    n = (cfg.DAYS - cfg.FIRST_TEST) * cfg.PER_DAY
    shape = (n, len(cfg.HORIZONS))
    _validate_curve(truth, shape)
    _validate_curve(latent, shape)
    check(np.isin(truth, (0., 1.)).all() and set(curves) == set(cfg.ARMS), "Invalid scoring panel")
    results = {}
    for arm in cfg.ARMS:
        p = curves[arm]
        _validate_curve(p, shape)
        loss = (p - truth) ** 2
        expected = (p - latent) ** 2 + latent * (1 - latent)
        results[arm] = {
            "brier": float(loss.mean()),
            "expected_brier": float(expected.mean()),
            "brier_by_day": loss.mean(axis=0).tolist(),
            "mean_forecast_minus_outcome_by_day": (p - truth).mean(axis=0).tolist(),
        }
    return results


def name(a, b):
    return a + "_minus_" + b


def oracle_gains(ideal):
    """Expected value of extra information under nested conditioning sets."""
    comparisons = (("flags", "structure"), ("both", "flags"), ("both", "tokens"),
                   ("both", "pixels"), ("both", "structure"))
    result = {}
    for rich, base in comparisons:
        gap = (ideal[rich] - ideal[base]) ** 2
        result[rich + "_over_" + base] = {"gain": float(gap.mean()), "gain_by_day": gap.mean(axis=0).tolist()}
    return result


def run_one(seed, world):
    data, reference = generate(seed, world)
    panel = forecast(data, seed)
    rows = panel.rows
    truth = labels(data.events[rows])
    metrics = score_panel(truth, reference.latent_mean[rows], panel.curves)
    ideal = {arm: values[rows] for arm, values in reference.ideal.items()}
    gains = oracle_gains(ideal)
    if world in ("null", "outage"):
        check(max(item["gain"] for item in gains.values()) < 1e-24, "Unexpected oracle information")
    if world == "presence":
        check(gains["both_over_flags"]["gain"] < 1e-24, "Uninformative cues became predictive")
    if world in ("selected", "random"):
        check(min(gains[arm]["gain"] for arm in ("both_over_tokens", "both_over_pixels")) > 0,
              "Complementary signal missing")
    if world == "outage":
        for arm in ("flags", "tokens", "pixels", "both", "shuffled"):
            check(np.array_equal(panel.curves[arm], panel.curves["structure"]), "Fallback changed in outage")
    deltas = {
        name(a, b): {key: metrics[a][key] - metrics[b][key] for key in ("brier", "expected_brier")}
        for a, b in cfg.CONTRASTS
    }
    return {"opportunities": int(len(rows)), "metrics": metrics, "paired": deltas, "oracle": gains}


def summarize(results, stage):
    check(stage in ("pilot", "confirm"), "Unknown stage")
    seeds = cfg.PILOT if stage == "pilot" else cfg.CONFIRM
    check(tuple(record["seed"] for record in results) == seeds
          and all(set(record["worlds"]) == set(cfg.WORLDS) for record in results), "Incomplete replicate set")
    summary = {}
    for world in cfg.WORLDS:
        paired = {}
        for a, b in cfg.CONTRASTS:
            contrast = name(a, b)
            delta = np.array([item["worlds"][world]["paired"][contrast]["brier"] for item in results])
            check(np.isfinite(delta).all(), "Nonfinite comparison")
            mean = float(delta.mean())
            stats = {"mean": mean}
            if stage == "confirm":
                se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
                primary = world == cfg.PRIMARY_WORLD and (a, b) in cfg.PRIMARY
                alpha = cfg.FAMILY_ERROR / (len(cfg.PRIMARY) if primary else 1)
                radius = float(t.ppf(1 - alpha / 2, len(delta) - 1)) * se
                stats.update(mcse=se, confidence=1 - alpha, primary=primary,
                             interval=[mean - radius, mean + radius])
            paired[contrast] = stats
        summary[world] = paired
    return summary
