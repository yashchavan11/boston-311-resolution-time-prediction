"""M6. Test whether lagged errors survive a fresh, fully mature publication."""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from benchmarks.new_modeling import clock_blend as cb, common, maturity as stats, maturity_data as data
from benchmarks.new_modeling import lagged_errors as model, optional_area as m5, optional_area_study as ref
from benchmarks.new_modeling.maturity_replay import StudyError, prepare, require
from benchmarks.request_signals import common as output, report_fields as rule
from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, SETTING, Table, stat

PLAN = "00db3ee02f11b2065c07aa866792c340e60e5083"
PLAN_FILE = "docs/product/lagged_errors_plan.md"
PLAN_SHA = "aab98de8ec99084034e724770b9f50c13fd7828aa0351dd9dd235fe4ddb4b87f"
M5_SCORES = "24e31a1f0b0235cf1fcf1713f7091dba3025a617b4b3aa05e407723620ad7716"
N = ref.m4.PUBLISHED_N
SCHEDULES = ("scheduled", "one_publication_late")
METHODS = ("baseline", "recent", "stale")
BASE = {"question": KEY, "population": KEY, "schedule": KEY, "requests": COUNT}
CONTRASTS = (("recent", "baseline"), ("recent", "stale"), ("stale", "baseline"))
FOCUS = ("primary", "initial_support")
EFFECT = ("difference", "relative_pct", "difference_low", "difference_high", "relative_low_pct", "relative_high_pct")
TABLES = {
    "scores": Table({**BASE, "method": KEY, "brier": stat("requests"), "worded_brier": stat("requests")}),
    "calibration": Table({**BASE, "method": KEY, "hours": SETTING, "gap": stat("requests"), "ece": stat("requests")}),
    "paired": Table({**BASE, "method": KEY, "control": KEY, "block_days": SETTING, "blocks": OTHER,
                     "folds_better": OTHER, "worded_difference": stat("requests"),
                     **{f: stat("requests") for f in EFFECT}}),
    "direction": Table({**BASE, "method": KEY, "realized_gain": stat("requests"), "scale_bound": stat("requests")}),
    "mix": Table({"requests": COUNT, "method": KEY, "period_change": stat("requests"), "service_mix": stat("requests"),
                  "within_groups": stat("requests")}),
    "prior": Table({"question": KEY, "population": KEY, "method": KEY, "requests": COUNT,
                    "m5_refit": stat("requests"), "difference": stat("requests"), "relative_pct": stat("requests")}),
    "decision": Table({"question": KEY, "population": KEY, "screen": KEY, "ambition": KEY}),
    "provenance": Table({"plan": KEY, "snapshot": KEY, "input_sha256": KEY, "source_sha256": KEY, "scores_sha256": KEY,
                         "seed": SETTING, "draws": SETTING, "started_utc": OTHER, "elapsed_seconds": OTHER}),
}


def verified(path, digest):
    raw = (data.ROOT / path).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == digest, "Plan or calibration reference changed")
    return raw


def identity():
    h = hashlib.sha256(ref.identity().encode("ascii"))
    h.update(verified(PLAN_FILE, PLAN_SHA))
    for filename in ("lagged_errors.py", "lagged_errors_study.py"):
        h.update((data.ROOT / "benchmarks" / "new_modeling" / filename).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def previous():
    table = pd.read_csv(io.BytesIO(verified("reports/optional_area/scores.csv", M5_SCORES)))
    picked = table[(table.area == m5.WITH) & table.method.isin(["incumbent", "smooth_odds"])]
    require(len(picked) == 8 and not rule.check("scores", picked, ref.TABLES), "Invalid prior mass")
    return picked.set_index(["question", "population", "method"], verify_integrity=True)


def direction(y, p, adjusted):
    """In-sample, nonnegative, single-direction least squares. No scale is retained."""
    require(p.shape == y.shape == adjusted.shape and p.ndim == 2 and
            np.isin(y, (0, 1)).all() and
            all(((a >= 0) & (a <= 1)).all() for a in (p, adjusted)), "Invalid direction inputs")
    d = adjusted - p
    cross = np.mean((y - p) * d)
    size = np.mean(d * d)
    gain = 2 * cross - size
    bound = max(0., cross) ** 2 / size if size else 0.
    require(gain <= bound + 1e-12 and bound <= np.mean((y - p) ** 2) + 1e-12,
            "Invalid single-direction diagnostic")
    return {"realized_gain": gain, "scale_bound": bound}


def composition(service, late, y, losses):
    """Compare two fixed periods with a common grouping. Release all three totals or none."""
    require(late.dtype == bool and service.shape == late.shape == (len(y),)
            and all(a.shape == late.shape and np.isfinite(a).all() for a in losses.values()),
            "Misaligned decomposition")
    _, group = np.unique(service, return_inverse=True)
    periods = [~late, late]
    sizes = np.stack([np.bincount(group[m], minlength=group.max() + 1) for m in periods])
    keep = (sizes >= 200).all(axis=0)
    _, pooled = np.unique(np.where(keep[group], group, -1), return_inverse=True)
    count = np.stack([np.bincount(pooled[m], minlength=pooled.max() + 1) for m in periods])
    if count.min() < 200:
        return []
    for period in periods:
        for j in range(count.shape[1]):
            mask = period & (pooled == j)
            if any(not rule.share_is_safe(n, int(mask.sum())) for n in y[mask].sum(axis=0)):
                return []
    weights = count / count.sum(axis=1, keepdims=True)
    result = []
    for name, loss in losses.items():
        levels = np.stack([np.bincount(pooled[m], weights=loss[m]) for m in periods]) / count
        mix = np.sum((weights[1] - weights[0]) * levels.mean(axis=0))
        within = np.sum(weights.mean(axis=0) * (levels[1] - levels[0]))
        delta = loss[late].mean() - loss[~late].mean()
        require(abs(delta - mix - within) < 1e-10, "Service decomposition failed")
        result.append({"requests": len(y), "method": name, "period_change": delta,
                       "service_mix": mix, "within_groups": within})
    return result


def paired(info, a, b, dates, left, right, words):
    folds = stats.blocks_for(dates, 14)
    require(len(np.bincount(folds)) == 8 and min(np.bincount(folds)) >= rule.SMALL, "Incomplete folds")
    wins = int((np.bincount(folds, weights=a - b) < 0).sum())
    point = stats.comparison(b, a)
    for days in (7, 14):
        yield {**info, "method": left, "control": right, "block_days": days, "folds_better": wins,
               "difference": point["difference"], "relative_pct": point["relative_pct"],
               "worded_difference": (words[left] - words[right]).mean(),
               **stats.intervals(b, a, stats.blocks_for(dates, days))}


def decision(pairs, calibration):
    chosen = {(r["schedule"], r["population"], r["control"]): r for r in pairs
              if r["method"] == "recent" and r["block_days"] == 7 and r["question"] == "primary"}
    recent = chosen["scheduled", "initial_support", "baseline"]
    ece = {(r["method"], r["hours"]): r["ece"] for r in calibration
           if r["question"] == "primary" and r["population"] == "initial_support" and r["schedule"] == "scheduled"}
    met = (recent["relative_pct"] <= -1 and recent["difference_high"] < 0 and recent["folds_better"] >= 6
           and recent["worded_difference"] < 0 and chosen["scheduled", "initial_support", "stale"]["difference"] < 0
           and chosen["one_publication_late", "initial_support", "baseline"]["difference"] < 0
           and chosen["scheduled", "all", "baseline"]["difference"] <= 0
           and all(ece["recent", h] <= ece["baseline", h] + .01 for h in cb.Q_HOURS[1:]))
    return {"question": FOCUS[0], "population": FOCUS[1], "screen": "research" if met else "stop",
            "ambition": "met" if recent["relative_pct"] <= -5 else "missed"}


def evaluate(view, masks, methods, prior):
    require(set(methods) == set(SCHEDULES), "Missing publication schedule")
    reports = {k: [] for k in TABLES if k not in {"provenance", "decision"}}
    for schedule in SCHEDULES:
        forecasts = methods[schedule]
        require(set(forecasts) == set(METHODS), "Wrong method set")
        for arr in forecasts.values():
            cb.check_curves(arr)
            require(len(arr) == len(view.rows), "Missing eligible rows")
        for q, columns in cb.QUESTIONS.items():
            for pop in stats.POPS:
                key = (q, pop)
                use = masks[key]
                truth = view.labels[use][:, columns]
                require(len(truth) == N[key], "Changed mature population")
                stats.protect_outcomes(truth)
                if len(columns) > 1:
                    stats.protect_outcomes(np.diff(truth, axis=1))
                if pop == "initial_support":
                    stats.protect_outcomes(view.labels[masks[q, "all"] & ~use][:, columns])
                dates = view.dates[use]
                info = {"question": q, "population": pop, "schedule": schedule, "requests": len(truth)}
                losses, words = {}, {}
                baseline = forecasts["baseline"][use][:, columns]
                for name in METHODS:
                    pred = forecasts[name][use][:, columns]
                    group = {**info, "method": name}
                    raw = losses[name] = stats._loss(pred, truth)
                    phrased = words[name] = stats._loss(m5.phrase_midpoint(pred), truth)
                    reports["scores"].append({**group, "brier": raw.mean(), "worded_brier": phrased.mean()})
                    if name != "baseline":
                        evidence = direction(truth, baseline, pred)
                        require(abs((losses["baseline"] - raw).mean() - evidence["realized_gain"]) < 1e-11,
                                "Brier decomposition failed")
                        reports["direction"].append({**group, **evidence})
                    for j, col in enumerate(columns):
                        gap, ece = stats.calibration(pred[:, j], truth[:, j])
                        reports["calibration"].append({**group, "hours": cb.Q_HOURS[col], "gap": gap, "ece": ece})
                    if schedule == "scheduled":
                        control = prior.loc[q, pop, "smooth_odds"]
                        incumbent = prior.loc[q, pop, "incumbent"]
                        require(control.requests == incumbent.requests == len(raw), "Earlier denominator mismatch")
                        if name == "baseline":
                            require(abs(raw.mean() - control.brier) <= 1e-9 and
                                    abs(phrased.mean() - control.worded_brier) <= 1e-9, "M5 reconstruction differs")
                        delta = raw.mean() - incumbent.brier
                        reports["prior"].append({"question": q, "population": pop, "method": name, "requests": len(raw),
                                                 "m5_refit": incumbent.brier, "difference": delta,
                                                 "relative_pct": 100 * delta / incumbent.brier})
                for left, right in CONTRASTS:
                    reports["paired"].extend(paired(info, losses[left], losses[right], dates, left, right, words))
                if key == FOCUS and schedule == "scheduled":
                    ids = view.groups["service"][view.rows[use]]
                    late = (dates >= stats.FOLDS[4].train_cutoff).to_numpy()
                    reports["mix"] = composition(ids, late, truth, losses)
    reports["decision"] = [decision(reports["paired"], reports["calibration"])]
    return {key: pd.DataFrame(records, columns=list(TABLES[key].fields)) for key, records in reports.items()}


def provenance(start, elapsed):
    return pd.DataFrame([{"plan": PLAN, "snapshot": data.SNAPSHOT, "input_sha256": data.TABLE_SHA,
                          "source_sha256": identity(), "scores_sha256": M5_SCORES, "seed": stats.SEED,
                          "draws": stats.DRAWS, "started_utc": start, "elapsed_seconds": round(elapsed, 3)}])


def validate(tables):
    sizes = {"scores": (24,), "calibration": (48,), "paired": (48,), "direction": (16,),
             "prior": (12,), "decision": (1,), "mix": (0, 3), "provenance": (1,)}
    groups = {"question": set(cb.QUESTIONS), "population": set(stats.POPS), "method": set(METHODS),
              "control": set(METHODS), "schedule": set(SCHEDULES), "hours": set(cb.Q_HOURS), "block_days": {7, 14},
              "ambition": {"met", "missed"}, "screen": {"research", "stop"}}
    require(set(tables) == set(TABLES) == set(sizes), "Unexpected M6 report")
    for k, frame in tables.items():
        require(len(frame) in sizes[k] and frame.columns.is_unique and set(frame) == set(TABLES[k].fields)
                and not frame.isna().any().any(), "Invalid M6 report schema")
        if k == "provenance":
            item = frame.iloc[0]
            dt = datetime.strptime(item.started_utc, "%Y-%m-%dT%H:%M:%SZ")
            require(0 < item.elapsed_seconds < 86400 and
                    frame.equals(provenance(dt.strftime("%Y-%m-%dT%H:%M:%SZ"), item.elapsed_seconds)),
                    "M6 provenance mismatch")
        elif len(frame):
            key = [field for field in frame if field in groups]
            require(not frame.duplicated(key).any(), "Duplicate M6 panel")
            for field in frame:
                if field in groups:
                    require(frame[field].isin(groups[field]).all(), "Unexpected M6 label")
                else:
                    require(pd.api.types.is_numeric_dtype(frame[field]) and np.isfinite(frame[field]).all(),
                            "Unclassified M6 value")
            if "requests" in frame:
                require(pd.api.types.is_integer_dtype(frame.requests) and
                        all(r.requests == N[FOCUS if k == "mix" else (r.question, r.population)] for r in frame.itertuples()),
                        "Unapproved group")
        require(not rule.check(k, frame, TABLES), "M6 disclosure checks failed")


def run(folder):
    require(not folder.exists() and not folder.is_symlink(), "M6 evidence exists")
    start, clock = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), time.perf_counter()
    stats._verify_configuration()
    digest, prior = identity(), previous()
    cases = data.load_development()
    stats.pilot(cases)
    first = prepare(cases, pilot=True)
    pilot = model.replay(cases, first, late=0)
    for name in METHODS:
        cb.check_curves(pilot[name])
    common.say("M6 historical pilot verified. No outcomes reported.")
    view = prepare(cases)
    masks = stats.populations(view)
    stats._check_cohorts(view, masks)
    forecasts = {name: model.replay(cases, view, late=lag) for lag, name in enumerate(SCHEDULES)}
    require(np.array_equal(view.rows[:len(first.rows)], first.rows)
            and all(np.allclose(forecasts["scheduled"][name][:len(first.rows)], pilot[name], atol=1e-12, rtol=0)
                    for name in METHODS), "First fold changed after extending the evaluation")
    tables = evaluate(view, masks, forecasts, prior)
    require(identity() == digest, "Source changed during M6")
    tables["provenance"] = provenance(start, time.perf_counter() - clock)
    validate(tables)
    folder.mkdir(parents=True, exist_ok=False)
    for name, frame in tables.items():
        output.write(frame.round(9), folder, name, spec=TABLES[name])
    common.say("M6 matched the four prior control panels. Only registered aggregate results were written.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    try:
        run(data.ROOT / ("reports" if args.publish else "outputs") / "lagged_errors")
    except (StudyError, data.DevelopmentDataError) as exc:
        print(f"M6 stopped. {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print("M6 stopped at " + type(exc).__name__ + ". No diagnostics displayed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
