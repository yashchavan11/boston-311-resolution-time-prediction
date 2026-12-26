"""Training-only signal study. The public prediction path accepts no private inputs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import t

import generator as gen
import hazards as hz
import settings as cfg
import settings_followup as spec
import study as first

check = gen.check
ARMS = spec.ARMS


def conditional(model, cells, visible):
    """Return the teacher's fitted probabilities even for absent materials."""
    x = hz.internal_design(model.arm, cells, visible, model.known)
    return hz._predict(x, model.coefficients)


@dataclass(frozen=True)
class Teachers:
    public: hz.PublicModel
    flags: hz.InternalModel
    full: hz.InternalModel

    def teach(self, cells, visible):
        public = self.public.predict(cells)
        availability = conditional(self.flags, cells, visible)
        content = conditional(self.full, cells, visible)
        legacy = self.full.predict(cells, visible, public)
        empty = ~(visible.text | visible.image)
        check(np.array_equal(legacy[~empty], content[~empty])
              and np.array_equal(legacy[empty], public[empty]), "Unexpected fallback behavior")
        return dict(self=public, fallback=legacy, availability=availability, content=content)


class Records:
    """Predictions produced before their outcome rows can be used by any model."""
    def __init__(self, days):
        self.days = days
        self.issued = np.full(len(days), -1, dtype=np.int32)
        self.values = {k: np.full((len(days), len(cfg.HORIZONS), 3), np.nan) for k in ARMS[1:]}

    def put(self, anchor, train, later, predictions):
        check(anchor in range(cfg.FIRST_TEACHER, cfg.DAYS, cfg.BLOCK)
              and np.array_equal(train, first.training_rows(self.days, anchor))
              and np.array_equal(later, first.test_rows(self.days, anchor))
              and (self.days[train] + cfg.MATURITY < anchor).all()
              and (self.issued[later] == -1).all(), "Invalid teacher chronology")
        check(set(predictions) == set(self.values), "Incomplete teacher family")
        for name, scores in predictions.items():
            check(self.values[name][later].shape == scores.shape, "Unaligned teacher")
            gen.incidence(scores)
        self.issued[later] = anchor
        for name in self.values:
            self.values[name][later] = predictions[name]

    def targets(self, anchor, train):
        check(np.array_equal(train, first.training_rows(self.days, anchor)), "Changed student rows")
        days, issued = self.days[train], self.issued[train]
        eligible = days >= cfg.FIRST_TEACHER
        expected = ((days - cfg.FIRST_TEACHER) // cfg.BLOCK) * cfg.BLOCK + cfg.FIRST_TEACHER
        check((issued[~eligible] == -1).all() and np.array_equal(issued[eligible], expected[eligible])
              and (days + cfg.MATURITY < anchor).all(), "Missing or future teacher")
        return eligible, {name: v[train] for name, v in self.values.items()}


def public_predict(fitted, cells, count):
    """Student inference has only the public cells and matched daily counts."""
    check(tuple(fitted) == ARMS and all(type(m) is hz.PublicModel for m in fitted.values()),
          "Private teacher in public prediction")
    curves = {}
    for name, model in fitted.items():
        curves[name] = (1 - cfg.BLEND_WEIGHT) * count + cfg.BLEND_WEIGHT * gen.incidence(model.predict(cells))
    return curves


def walk(sample, last=cfg.DAYS):
    """Teacher generation and student estimation share the frozen eligibility clock."""
    check(last in range(cfg.FIRST_TEST + cfg.BLOCK, cfg.DAYS + 1, cfg.BLOCK), "Partial scoring block")
    x = sample.context
    channels = gen.visible(x, sample.material)
    records = Records(x.day)
    opportunities = []
    per_arm = {k: [] for k in ARMS}
    for anchor in range(cfg.FIRST_TEACHER, last, cfg.BLOCK):
        train, query = first.training_rows(x.day, anchor), first.test_rows(x.day, anchor)
        historical = x.cell[train]
        observed = sample.events[train]
        model = hz.fit_public(historical, observed)
        if anchor >= cfg.FIRST_TEST:
            eligible, soft = records.targets(anchor, train)
            fitted = {"hard": model}
            for name in ARMS[1:]:
                fitted[name] = hz.fit_public(historical, observed, soft=soft[name], eligible=eligible)
            counts = first.daily_count(sample, query)
            combined = public_predict(fitted, x.cell[query], counts)
            for name in ARMS:
                per_arm[name].append(combined[name])
            opportunities.append(query)
        # These labels first enter a later fit after the complete embargo.
        if anchor + cfg.BLOCK < last:
            past = channels.take(train)
            teachers = Teachers(model,
                hz.fit_internal("flags", historical, past, observed),
                hz.fit_internal("both", historical, past, observed))
            predictions = teachers.teach(x.cell[query], channels.take(query))
            records.put(anchor, train, query, predictions)
    rows = np.concatenate(opportunities)
    check(np.array_equal(rows, np.flatnonzero((x.day >= cfg.FIRST_TEST) & (x.day < last))),
          "Incomplete or duplicate test filings")
    forecasts = {k: np.concatenate(v) for k, v in per_arm.items()}
    for curve in forecasts.values():
        first._validate_curve(curve, (len(rows), len(cfg.HORIZONS)))
    return first.Panel(rows, forecasts)


def oracle_shift(world):
    """Exact conditional target identity across all public cells and risk sets.

    No fitted teacher, realized outcome, study input or synthetic sample enters.
    The unconditional mean is recomputed after each survival transition.
    """
    cells = np.arange(cfg.N_CELLS)
    day = np.full(cfg.N_CELLS, cfg.FIRST_TEST)
    world_law = gen.law(gen.Context(day, day * cfg.SLOTS, cells), world)
    shape = world_law.prior.shape
    reach = np.ones(shape, dtype=float)
    errors = []
    implications = []
    for j in range(len(cfg.HORIZONS)):
        mass = world_law.prior * reach
        mass /= mass.sum(1, keepdims=True)
        prob = world_law.hazards[:, :, j, :]
        public = np.einsum("is,isk->ik", mass, prob)
        p_missing = (1 - world_law.text) * (1 - world_law.image)
        unobserved = mass * p_missing
        p0 = unobserved.sum(axis=1, keepdims=True)
        absent = np.einsum("is,isk->ik", unobserved, prob) / p0
        expectation = cfg.SOFT_WEIGHT * p0 * (public - absent)
        # Average over every flag pair and hidden state independently.
        direct = np.zeros_like(public)
        normal = np.zeros_like(public)
        for a in (0, 1):
            for b in (0, 1):
                joint = mass * gen.probability(a, world_law.text) * gen.probability(b, world_law.image)
                contribution = np.einsum("is,isk->ik", joint, prob)
                normal += contribution
                direct += contribution if a or b else joint.sum(1, keepdims=True) * public
        gap = cfg.SOFT_WEIGHT * (direct - normal)
        check(np.allclose(normal, public, rtol=0, atol=1e-14)
              and np.allclose(gap, expectation, rtol=0, atol=1e-14)
              and np.allclose(gap.sum(1), 0, rtol=0, atol=1e-14), "Population identity failed")
        errors.append(float(np.abs(expectation - gap).max()))
        implications.append(float(np.abs(gap[:, 1]).max()))
        reach *= prob[:, :, 0]
    if world in ("null", "random", "outage"):
        check(max(implications) < 1e-14, "Unexpected ideal bias")
    else:
        check(min(implications) > 0, "Missingness effect vanished")
    return {"max_abs_closure_target_bias_by_interval": implications, "max_identity_error": max(errors)}


def simulate(seed, world):
    sample, reference = gen.generate(seed, world)
    panel = walk(sample)
    rows = panel.rows
    truth = gen.labels(sample.events[rows])
    public_mean = reference.ideal["structure"][rows]
    check(len(rows) == 56 * 64, "Unexpected population size")
    output = {}
    for name, curve in panel.curves.items():
        loss = np.square(curve - truth)
        risk = np.square(curve - public_mean) + public_mean * (1 - public_mean)
        output[name] = {"brier": float(loss.mean()), "brier_by_horizon": loss.mean(0).tolist(),
                        "conditional_risk": float(risk.mean())}
    return output


def summary(samples, stage):
    check(stage in ("pilot", "confirm"), "Unknown stage")
    seeds = spec.PILOT if stage == "pilot" else spec.CONFIRM
    check(tuple(item["seed"] for item in samples) == seeds, "Missing or duplicate seeds")
    for s in samples:
        check(set(s["worlds"]) == set(spec.WORLDS), "Missing scenario")
        for arms in s["worlds"].values():
            check(set(arms) == set(ARMS), "Missing arm")
            for row in arms.values():
                check(len(row["brier_by_horizon"]) == 3 and
                      abs(row["brier"] - np.mean(row["brier_by_horizon"])) < 1e-12
                      and all(0 <= x <= 1 for x in (row["brier"], row["conditional_risk"])), "Invalid loss")
    by_world = {}
    for world in spec.WORLDS:
        arms = [s["worlds"][world] for s in samples]
        matched = {}
        for base in spec.COMPARISONS:
            def differences(field):
                return np.asarray([a["content"][field] for a in arms]) - np.asarray([a[base][field] for a in arms])
            delta = differences("brier")
            mean = float(delta.mean())
            block = {"mean": mean, "reference_mean": float(np.mean([a[base]["brier"] for a in arms])),
                     "by_horizon": differences("brier_by_horizon").mean(axis=0).tolist(),
                     "conditional_risk_difference": float(differences("conditional_risk").mean())}
            block["relative_percent"] = 100 * mean / block["reference_mean"]
            if stage == "confirm":
                error = spec.ERROR / (len(spec.COMPARISONS) if world == spec.PRIMARY else 1)
                se = float(np.std(delta, ddof=1) / np.sqrt(len(delta)))
                radius = float(t.ppf(1 - error / 2, len(delta) - 1) * se)
                block.update(interval=[mean-radius, mean+radius], mcse=se, confidence=1-error)
            matched["content_minus_" + base] = block
        by_world[world] = matched
    return by_world
