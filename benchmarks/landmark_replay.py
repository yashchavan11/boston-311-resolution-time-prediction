"""Run a small generated landmark and deadline study with no external inputs."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.landmark_history import (
    DAY, DEADLINES, HOUR, MINUTE, Filings, Questions, earlier_counts, evidence,
    local_pressure, shrink,
)
from benchmarks.landmark_models import Chronology, mix, paired_trees
from benchmarks.paired_time import compare
from b311.resident_lab.deadlines import batch


def simulate(seed=86514, per_day=62):
    """Eight invented services. File difficulty and a competing queue exit vary by area."""
    rng = np.random.default_rng(seed)
    days = 180
    t = np.arange(days * per_day, dtype=np.int64)
    openings = t // per_day * DAY + (t % per_day * 1440 // per_day) * MINUTE
    service = rng.integers(1, 9, len(t))
    area = rng.integers(1, 6, len(t))
    delay = 1.0 + .31 * (service - 4) + .65 * (area == 4) + .2 * (area == 5)
    # One fast service exercises the alternate-deadline path even at intake.
    delay -= 1.05 * (service == 1)
    delay += .35 * np.sin(2 * np.pi * openings / (28 * DAY))
    closure = np.rint(rng.lognormal(delay, 1.25) * DAY).astype("int64")
    competing = np.rint(rng.exponential(35., len(t)) * DAY).astype("int64")
    reported = np.where(rng.random(len(t)) < .18, 0, area)
    duration = np.minimum(closure, competing)
    # The last seven dates are for label maturity only.
    cutoff = days * DAY
    stops = np.minimum(openings + duration, cutoff)
    event = (closure < competing) & (openings + closure < cutoff)
    shift = (openings // (4 * HOUR)) % 6
    return Filings(openings, stops, event, service, service // 3, openings // DAY % 7, shift, reported)


def questions(h, *, later, seed=457):
    rng = np.random.default_rng(seed)
    sampled = np.exp(rng.uniform(np.log(60.), np.log(43200.), len(h.opened)))
    age = (sampled.astype("int64") if later else np.full(len(sampled), 5, "int64")) * MINUTE
    arrived = h.opened + age
    origin = arrived if later else h.opened
    start = 68 * DAY
    week = (origin - start) // (7 * DAY)
    ok = (arrived < h.stopped) & (week < 15) & (origin + 7 * DAY < 180 * DAY)
    source = np.flatnonzero(ok)
    # The prior morning is strictly earlier than the check, even at midnight.
    cutoff = ((origin[ok] - 1) // DAY) * DAY
    q = Questions(source, cutoff, age[ok], later)
    clock = Chronology(source, origin[ok], cutoff, np.maximum(week[ok] // 2, -1),
                       tuple(start + (14 * k - 1) * DAY for k in range(8)))
    y = h.event[ok, None] & (h.stopped[ok, None] <= origin[ok, None] + DEADLINES)
    return q, clock, y.astype(float), week[ok]


def replay(h, *, later):
    q, clock, y, weeks = questions(h, later=later)
    src = q.source
    counts = earlier_counts(h, q)
    p = shrink(counts)
    x = np.column_stack([h.service[src], h.family[src], h.weekday[src], h.shift[src],
                         np.log1p(q.age / HOUR), p["city"], p["family"], p["service"],
                         p["weekday"], p["shift"], p["recent"]])
    area = h.area[src]
    geo = np.column_stack([area, local_pressure(h, q), p["local"], p["area"]])
    geo[area == 0] = 0.
    base, regional, used = paired_trees(clock, y, x, p["service"], geo, area > 0)
    plain, _ = mix(clock, y, [p["service"], base], np.ones(len(src), dtype=bool), weekly=later)
    model, _ = mix(clock, y, [p["service"], base, regional, p["local"]], used, weekly=later)
    model[~used] = plain[~used]
    full = clock.fold >= 0
    horizon = slice(2, 3) if later else slice(0, 3)
    gain = compare(y[full, horizon], plain[full, horizon], model[full, horizon], weeks[full], family_size=1)
    count, yes, no = evidence(h, q)
    # This example demonstrates the deadline rule. No Boston service policy is inferred here.
    supported = (count[:, None] >= 100) & (yes >= 11) & (no >= 11)
    days, tenths = batch(model[full], supported[full], q.age[full] // 1_000_000_000)
    extra = (days > 0) & (days < 7)
    gap = None
    if extra.any():
        j = np.searchsorted([1, 3, 7], days[extra])
        gap = float((tenths[extra] / 10. - y[full][extra, j]).mean())
    return {
        "opportunities": int(full.sum()),
        "loss": "remaining_week_brier" if later else "filing_mean_brier",
        "no_area": round(gain.control, 6),
        "optional_area": round(gain.candidate, 6),
        "relative_gain_pct": round(gain.improvement, 2),
        "window_range_pct": [round(v, 2) for v in gain.window],
        "weekly_answers": int((days == 7).sum()),
        "additional_answers": int(extra.sum()),
        "new_display_gap_pp": None if gap is None else round(100. * gap, 2),
    }


def main():
    h = simulate()
    print(json.dumps({"source": "entirely synthetic", "intake": replay(h, later=False),
                      "waiting": replay(h, later=True)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
