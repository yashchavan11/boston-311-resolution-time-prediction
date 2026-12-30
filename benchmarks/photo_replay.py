"""Rehearse the optional image comparison on invented frozen feature vectors.

Run with python -I -B benchmarks/photo_replay.py. This is the CPU reference
for the matched designs, earlier-only centering, permutation and selection.
It never downloads media or opens a model. A nonzero simulated signal is a
property of this generator and says nothing about real predictive value.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.resident_lab import inputs
from b311.resident_lab.ensemble import check, probabilities
from benchmarks import after_filing as ref, mini_training, visual_gate
from benchmarks.landmark_models import Chronology, WEEK


WIDTH = 512
ARMS = ("flag", "pixels", "shuffled")


@dataclass(frozen=True)
class Sample:
    panel: ref.Invented
    decoded: np.ndarray
    delay: np.ndarray
    age_for_image: np.ndarray
    image: np.ndarray
    later: bool

    def available(self):
        return self.panel.clock.usable & visual_gate.available(self.decoded, self.delay, self.age_for_image)

    def timeline(self):
        c = self.panel.clock
        return Chronology(np.arange(len(c.fold)), c.observed, c.cutoff, c.fold, ref.PUBLICATIONS)


def generate(later=False):
    """Presence and content are both informative by design. All coordinates are invented."""
    panel = mini_training.population(later)
    n = len(panel.y)
    rng = np.random.default_rng(41173 + int(later))
    difficulty = rng.normal(size=n)
    offered = rng.random(n) < expit(.4 + .75 * difficulty)
    decoded = offered & (rng.random(n) >= .09)
    delay = np.where(offered, rng.choice([0, 120, 300, 301, 1800, 3600, 3601], n), -1)
    # All later observations are at least an hour old. Capping age at the upload
    # limit is equivalent for eligibility. The numeric clock keeps the actual age.
    age = np.full(n, 3600 if later else 300, np.int64)
    image = np.zeros((n, WIDTH), np.float32)
    image[:, :12] = rng.normal(size=(n, 12))
    image[:, 0] = difficulty + .3 * image[:, 0]
    image /= np.maximum(1.e-6, np.linalg.norm(image, axis=1, keepdims=True))
    truth = expit(logit(panel.prior) + 2.7 * panel.vectors[:, :1].astype(float) - difficulty[:, None])
    y = (rng.random((n, 1)) < truth).astype(float)
    # Keep even the generated future and failed vectors here to test exclusion downstream.
    return Sample(replace(panel, y=y), decoded, delay, age, image.astype(np.float16), later)


def project_block(features, usable, train, rows):
    """Normalize only with the eligible earlier mean. Unknown rows contribute exactly zero."""
    check(features.ndim == 2 and features.shape[0] == len(usable) and usable.dtype == bool)
    seen = train[usable[train]]
    out = np.zeros((len(rows), features.shape[1]), np.float32)
    if len(seen) < 32:
        return out
    mean = features[seen].mean(axis=0, dtype=np.float64).astype(np.float32)
    valid = usable[rows]
    centered = features[rows[valid]].astype(np.float32) - mean
    out[valid] = centered / np.maximum(1.e-6, np.linalg.norm(centered, axis=1, keepdims=True)) * np.float32(3.25)
    check(np.isfinite(out).all())
    return out


def permute(group, week, enabled, seed):
    """Shuffle only eligible training vectors within service, week and wording status."""
    check(group.ndim == 1 and group.shape == week.shape == enabled.shape and enabled.dtype == bool)
    order = np.arange(len(group))
    chosen = np.flatnonzero(enabled)
    ranked = chosen[np.lexsort((group[chosen], week[chosen]))]
    split = (np.diff(group[ranked]) != 0) | (np.diff(week[ranked]) != 0)
    rng = np.random.default_rng(seed)
    for part in np.split(ranked, 1 + np.flatnonzero(split)):
        if len(part) > 1:
            order[part] = rng.permutation(part)
    check(np.array_equal(enabled[order], enabled) and np.array_equal(group[order], group)
          and np.array_equal(week[order], week) and np.array_equal(np.sort(order), np.arange(len(group))))
    return order


def designs(sample, block):
    """Return common controls and a matched, shuffled training comparison."""
    panel = sample.panel
    enabled = sample.available()
    time = sample.timeline()
    time.validate()
    train, ask = time.split(block)

    def encode(rows):
        words = project_block(panel.vectors, panel.present, train, rows)
        pixels = project_block(sample.image, enabled, train, rows)
        flag = np.column_stack((panel.x[rows], panel.present[rows], words, enabled[rows]))
        return flag, pixels

    x, v = encode(train)
    z, w = encode(ask)
    group = 2 * panel.service[train] + panel.present[train]
    order = permute(group, time.observed[train] // WEEK, enabled[train], ref.SEED + 100 + block)
    full = np.column_stack((z, w))
    return train, ask, {
        "flag": (x, z),
        "pixels": (np.column_stack((x, v)), full),
        "shuffled": (np.column_stack((x, v[order])), full),
    }


def issue(sample, block):
    panel = sample.panel
    train, ask, models = designs(sample, block)
    out = {}
    for key, (x, z) in models.items():
        params = ref.fit_head(x, panel.service[train], panel.prior[train], panel.y[train], ref.SERVICES)
        out[key] = inputs.correction(params, z, panel.service[ask], panel.prior[ask])
    return ask, out


def compare(sample):
    panel, time, enabled = sample.panel, sample.timeline(), sample.available()
    base, _ = mini_training.walk(panel, "remaining" if sample.later else "intake")
    alt = {arm: np.full_like(panel.y, np.nan) for arm in ARMS}
    for j in range(len(time.publications)):
        ask, fitted = issue(sample, j)
        for arm in ARMS:
            alt[arm][ask] = fitted[arm]
    test = time.fold >= 0
    results = {"words": base}
    for arm in ARMS:
        p, weight = visual_gate.combine(time, panel.service, panel.y, base, alt[arm], enabled, weekly=sample.later)
        check(np.array_equal(p[test & ~enabled], base[test & ~enabled]))
        check(np.all(weight[~enabled | (time.fold == 0)] == 0.))
        probabilities(p[test])
        results[arm] = p
    results["always"] = np.where((test & enabled)[:, None], alt["pixels"], base)
    return results


def main():
    if len(sys.argv) != 1:
        raise SystemExit("This demonstration accepts no inputs.")
    print("Invented vectors and labels. Brier loss on all opportunities and on paired inputs.")
    with threadpool_limits(limits=1):
        for later in (False, True):
            sample = generate(later)
            results = compare(sample)
            panel = sample.panel
            test = panel.clock.fold >= 0
            joint = test & sample.available() & panel.present
            h = slice(2, 3) if later else slice(None)
            print("Remaining week" if later else "Days 1, 3 and 7 from filing")
            for name, p in results.items():
                error = (p[:, h] - panel.y[:, h]) ** 2
                print(f"{name:12} all {error[test].mean():.6f}    paired {error[joint].mean():.6f}")
    print("These checks do not measure Boston performance.")


if __name__ == "__main__":
    main()
