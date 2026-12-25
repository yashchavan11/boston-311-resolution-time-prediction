"""M7. Exploratory comparison on the M1 opening projection, with prior M5 alignment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import io
import json
from pathlib import Path
import platform
import re
import subprocess
import tempfile
import time

import lightgbm
import numpy as np
import pandas as pd

from benchmarks.new_modeling import area_mixture as model, clock_blend as cb, common
from benchmarks.new_modeling import maturity as stats, maturity_data as data
from benchmarks.new_modeling import optional_area as m5, optional_area_study as past, publication_replay as refit
from benchmarks.new_modeling.maturity_replay import StudyError, prepare, require
from benchmarks.request_signals import common as output, report_fields as rule
from benchmarks.request_signals.report_fields import COUNT, KEY, OTHER, SETTING, Table, stat

NAME = "area_mixture"
CLOCK = "%Y-%m-%dT%H:%M:%SZ"
REFERENCE = {
    "scores": "24e31a1f0b0235cf1fcf1713f7091dba3025a617b4b3aa05e407723620ad7716",
    "calibration": "eb3766221de757d926f2598be21b3804531efb8eb5ee8d950e1d4c156b525242",
    "decision": "95cc6ae46637677be819f0dfab51ff31817c8df4fa97621a53baef00de9f10b8",
    "provenance": "ac5b2ceccdc2bacd949232416793ad82e8c267cf5ae3c86e567ed4ca4f9c53ae",
}
COUNTS = {("primary", "all"): 57721, ("primary", "initial_support"): 45827,
          ("8h", "all"): 62902, ("8h", "initial_support"): 50328}
PANEL = {"question": KEY, "population": KEY, "requests": COUNT}
SCORES = {**PANEL, "method": KEY}
TABLES = {
    "scores": Table({**SCORES, "brier": stat("requests"), "worded_brier": stat("requests")}),
    "calibration": Table({**SCORES, "hours": SETTING, "gap": stat("requests"), "ece": stat("requests")}),
    "paired": Table({**PANEL, "control": KEY, "block_days": SETTING, "blocks": OTHER, "folds_better": OTHER,
                     "worded_difference": stat("requests"), "service_check": KEY,
                     **{name: stat("requests") for name in past.EFFECT}}),
    "decision": Table({"question": KEY, "best_simple": KEY, "joint_folds": OTHER, "ambition": KEY, "screen": KEY}),
    "provenance": Table({"plan": KEY, "implementation": KEY, "source": KEY, "input": KEY, "snapshot": KEY,
                         "seed": SETTING, "draws": SETTING, "days": SETTING, "strength": SETTING, "minutes": SETTING,
                         "started_utc": OTHER, "fit_seconds": OTHER, "elapsed_seconds": OTHER,
                         "numpy": OTHER, "lightgbm": OTHER, "pandas": OTHER, "python": OTHER}),
}


def identity():
    digest = hashlib.sha256(past.identity().encode("ascii"))
    for relative in ("docs/product/area_mixture_plan.md", "benchmarks/new_modeling/area_mixture.py",
                     "benchmarks/new_modeling/area_mixture_study.py", "b311/clock.py", "b311/features.py",
                     "b311/target.py", "b311/models.py", "b311/pooled.py"):
        digest.update(relative.encode("ascii") + b"\0")
        digest.update((data.ROOT / relative).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def reference():
    """Only earlier reviewed summary files. No saved predictions are used."""
    files = {}
    for name, expected in REFERENCE.items():
        path = data.ROOT / "reports" / "optional_area" / f"{name}.csv"
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == expected, "M5 aggregate fingerprint mismatch")
        files[name] = pd.read_csv(io.BytesIO(raw))
    meta = files["provenance"].iloc[0]
    require(meta.source == past.identity() and meta.input == data.TABLE_SHA and meta.plan == m5.PLAN,
            "M5 source or development lineage mismatch")
    return {key: files[key].loc[files[key].area == m5.WITHOUT].set_index(columns, verify_integrity=True)
            for key, columns in (("scores", ["question", "population", "method"]),
                                 ("calibration", ["question", "population", "method", "hours"]),
                                 ("decision", ["question"]))}


def verify(view, masks, methods, fixed, *, refitted=False):
    """Run the entire counts-only check before ever requesting a tree fit."""
    required = set(model.SIMPLE) | ({model.DEFAULT} if refitted else set())
    require(required <= set(methods), "Missing M5 control")
    for q, cols in cb.QUESTIONS.items():
        for pop in stats.POPS:
            keep = masks[q, pop]
            truth = view.labels[keep][:, cols]
            stats.protect_outcomes(truth)
            if len(cols) > 1:
                stats.protect_outcomes(np.diff(truth, axis=1))
            if pop == "initial_support":
                complement = view.labels[masks[q, "all"] & ~keep][:, cols]
                stats.protect_outcomes(complement)
                if len(cols) > 1:
                    stats.protect_outcomes(np.diff(complement, axis=1))
            for days in (7, 14):
                block = stats.blocks_for(view.dates[keep], days)
                require(len(np.unique(block)) == expected_blocks(q, days) and np.bincount(block).min() >= rule.SMALL,
                        "Insufficient chronological support")
            scores = {}
            for method in sorted(required):
                old = past.CONTROL if method == model.DEFAULT else method
                prior = fixed["scores"].loc[q, pop, old]
                require(int(keep.sum()) == prior.requests == COUNTS[q, pop], "M5 cohort mismatch")
                curve = methods[method]
                cb.check_curves(curve)
                p = curve[keep][:, cols]
                loss = scores[method] = stats._loss(p, truth).mean()
                words = stats._loss(m5.phrase_midpoint(p), truth).mean()
                tol = 1e-6 if method == model.DEFAULT else 1e-9
                require(abs(loss - prior.brier) <= tol and abs(words - prior.worded_brier) <= tol, "M5 loss mismatch")
                for j, col in enumerate(cols):
                    gap, ece = stats.calibration(p[:, j], truth[:, j])
                    old_row = fixed["calibration"].loc[q, pop, old, cb.Q_HOURS[col]]
                    require(abs(old_row.gap-gap) <= tol and abs(old_row.ece-ece) <= tol, "M5 calibration mismatch")
            if pop == "initial_support":
                best = min(model.SIMPLE, key=scores.get)
                require(best == fixed["decision"].loc[q, "best_simple"], "M5 comparator mismatch")


def expected_blocks(question, days):
    return (15 if question == "primary" else 16) if days == 7 else 8


def _joint_folds(wins):
    a, b = wins
    require(a.shape == b.shape == (8,) and a.dtype == b.dtype == bool, "Inconsistent fold comparison")
    return int((a & b).sum())


def _decision(summary, comparisons):
    info = summary["primary", "initial_support"]
    screen = (info["joint_folds"] >= 6 and info["stale_ok"] and info["service_mix_matters"]
              and info["calibration_ok"] and summary["primary", "all"]["both_better_or_equal"])
    primary = [r for r in comparisons if r["question"] == "primary" and r["population"] == "initial_support"]
    require(len(primary) == 4 and {(r["control"], r["block_days"]) for r in primary} ==
            {(control, d) for control in (model.DEFAULT, info["best_simple"]) for d in (7, 14)}, "Missing primary control")
    all_cases = [r for r in comparisons if r["question"] == "primary" and r["population"] == "all"]
    require(len(all_cases) == 4 and {(r["control"], r["block_days"]) for r in all_cases} ==
            {(control, d) for control in (model.DEFAULT, summary["primary", "all"]["best_simple"]) for d in (7, 14)},
            "Missing all-eligible control")
    screen &= all(r["service_check"] == "clear" for r in all_cases)
    screen &= all(r["relative_pct"] <= -1 and r["difference_high"] < 0 and r["worded_difference"] < 0
                  and r["service_check"] == "clear" for r in primary)
    results = []
    for q in cb.QUESTIONS:
        row = summary[q, "initial_support"]
        results.append({"question": q, "best_simple": row["best_simple"], "joint_folds": row["joint_folds"],
                        "ambition": ("met" if row["five_percent"] else "missed") if q == "primary" else "secondary",
                        "screen": ("research_only" if screen else "stop") if q == "primary" else "descriptive"})
    return pd.DataFrame(results)


def _check_changes(view, masks, methods):
    """No new pair of totals may isolate a tiny set of changed contributions.

    Inspect both the fixed support subset and its recoverable complement.
    A diagnostic phrase contrast that is unsafe removes both auxiliary
    phrase series in full. Missing primary wording suppresses every new
    phrase score, withholding the entire wording comparison and blocking
    any recommendation. A sparse probability contrast stops publication.
    No change counts or affected groups are emitted.
    """
    hidden = set()
    for q, cols in cb.QUESTIONS.items():
        supported = masks[q, "initial_support"]
        for sub in (supported, masks[q, "all"] & ~supported):
            target = view.labels[sub][:, cols]
            stats.protect_outcomes(target)
            raw, words = {}, {}
            for name, p in methods.items():
                raw[name] = stats._loss(p[sub][:, cols], target)
                words[name] = stats._loss(m5.phrase_midpoint(p[sub][:, cols]), target)
            def safe(a, b):
                changed = int(np.count_nonzero(np.abs(a-b) > 1e-14))
                return changed == 0 or changed >= rule.SMALL
            for a, b in combinations(methods, 2):
                if {a, b}.isdisjoint(model.MIXTURES):
                    continue
                require(safe(raw[a], raw[b]), "A probability contrast cannot be published")
                if not safe(words[a], words[b]):
                    if {a, b}.isdisjoint({model.LAG, model.POOL}):
                        hidden.update(model.MIXTURES)
                    else:
                        hidden.update({model.LAG, model.POOL})
    return hidden


def evaluate(view, masks, methods):
    require(set(methods) == set(model.MODELS), "Unexpected model comparison")
    for curve in methods.values():
        require(curve.shape == (len(view.rows), 4), "Missing matched forecast")
        cb.check_curves(curve)
    scores, comparisons, calibration, summary = [], [], [], {}
    hidden_words = _check_changes(view, masks, methods)
    service = view.groups["service"][view.rows]
    for q, cols in cb.QUESTIONS.items():
        for pop in stats.POPS:
            keep = masks[q, pop]
            truth, dates = view.labels[keep][:, cols], view.dates[keep]
            stats.protect_outcomes(truth)
            if len(cols) > 1:
                stats.protect_outcomes(np.diff(truth, axis=1))
            if pop == "initial_support":
                stats.protect_outcomes(view.labels[masks[q, "all"] & ~keep][:, cols])
            folds = stats.blocks_for(dates, 14)
            require(set(folds) == set(range(8)) and min(np.bincount(folds)) >= rule.SMALL, "Unsafe fold support")
            base = {"question": q, "population": pop, "requests": len(truth)}
            raw, worded, eces = {}, {}, {}
            for name in model.MODELS:
                p = methods[name][keep][:, cols]
                raw[name] = stats._loss(p, truth)
                worded[name] = stats._loss(m5.phrase_midpoint(p), truth)
                publish_words = name not in hidden_words
                scores.append({**base, "method": name, "brier": raw[name].mean(),
                               "worded_brier": worded[name].mean() if publish_words else np.nan})
                eces[name] = []
                for j, col in enumerate(cols):
                    gap, ece = stats.calibration(p[:, j], truth[:, j])
                    calibration.append({**base, "method": name, "hours": cb.Q_HOURS[col], "gap": gap, "ece": ece})
                    eces[name].append(ece)
            best = min(model.SIMPLE, key=lambda key: raw[key].mean())
            chosen = raw[model.MIX]
            wins, opponents = [], (model.DEFAULT, best)
            for opponent in opponents:
                control = raw[opponent]
                improvement = np.bincount(folds, weights=chosen - control) < 0
                wins.append(improvement)
                difference = stats.comparison(control, chosen)
                checked = refit.service_guard(service[keep], truth, chosen, control)
                for days in (7, 14):
                    comparisons.append({**base, "control": opponent, "block_days": days, "service_check": checked,
                                        "folds_better": int(improvement.sum()), "difference": difference["difference"],
                                        "relative_pct": difference["relative_pct"],
                                        "worded_difference": ((worded[model.MIX] - worded[opponent]).mean()
                                                              if model.MIX not in hidden_words else np.nan),
                                        **stats.intervals(control, chosen, stats.blocks_for(dates, days))})
            summary[q, pop] = {
                "best_simple": best, "joint_folds": _joint_folds(wins),
                "five_percent": chosen.mean() <= .95 * raw[best].mean(),
                "both_better_or_equal": all(chosen.mean() <= raw[k].mean() for k in opponents),
                "service_mix_matters": chosen.mean() < raw[model.POOL].mean(),
                "stale_ok": raw[model.LAG].mean() < raw[model.DEFAULT].mean(),
                "calibration_ok": all(np.max(np.subtract(eces[model.MIX], eces[k])) <= .01 for k in opponents),
            }
    return {"scores": pd.DataFrame(scores), "paired": pd.DataFrame(comparisons),
            "calibration": pd.DataFrame(calibration), "decision": _decision(summary, comparisons)}

def provenance(implementation, started, elapsed, fitting):
    return pd.DataFrame([dict(plan=model.PLAN, implementation=implementation, source=identity(), snapshot=data.SNAPSHOT,
                              input=data.TABLE_SHA, started_utc=started, elapsed_seconds=round(elapsed, 3),
                              fit_seconds=round(fitting, 3), seed=stats.SEED, draws=stats.DRAWS,
                              days=model.LOOKBACK, strength=model.PRIOR, minutes=m5.STEP,
                              numpy=np.__version__, lightgbm=lightgbm.__version__, pandas=pd.__version__,
                              python=platform.python_version())])


def validate(tables):
    """Fail closed on extra cells, substitutions, unknown settings and broken paired arithmetic."""
    require(set(tables) == set(TABLES), "Unreviewed output")
    groups = {"question": set(cb.QUESTIONS), "population": set(stats.POPS), "method": set(model.MODELS),
              "control": {*model.SIMPLE, model.DEFAULT}, "service_check": {"clear", "incomplete", "regression"},
              "best_simple": set(model.SIMPLE), "ambition": {"met", "missed", "secondary"},
              "screen": {"descriptive", "stop", "research_only"}, "hours": set(cb.Q_HOURS), "block_days": {7, 14}}
    expected = {"scores": 36, "calibration": 72, "paired": 16, "decision": 2, "provenance": 1}
    for name, frame in tables.items():
        require(len(frame) == expected[name] and frame.columns.is_unique and set(frame) == set(TABLES[name].fields),
                "Incomplete or unreviewed output panel")
        word_fields = {"scores": "worded_brier", "paired": "worded_difference"}
        withheld = word_fields.get(name)
        if name == "scores" and frame.worded_brier.isna().any():
            require(any(frame.worded_brier.isna().equals(frame.method.isin(group))
                        for group in ((model.LAG, model.POOL), model.MIXTURES)),
                    "Incomplete auxiliary suppression")
        if name == "paired":
            all_words = tables["scores"]
            missing = all_words.loc[all_words.method == model.MIX, "worded_brier"].isna().all()
            require(frame.worded_difference.isna().eq(missing).all(), "Inconsistent phrase suppression")
        required = frame.drop(columns=[withheld]) if withheld else frame
        require(not required.isna().any().any(), "Missing registered fields")
        if name == "provenance":
            r = frame.iloc[0]
            start = datetime.strptime(r.started_utc, CLOCK).strftime(CLOCK)
            require(re.fullmatch("[a-f0-9]{40}", r.implementation) and r.implementation != model.PLAN
                    and 0 < r.fit_seconds <= r.elapsed_seconds < 86400
                    and frame.equals(provenance(r.implementation, start, r.elapsed_seconds, r.fit_seconds)),
                    "Unverified program or run settings")
        else:
            for column in frame:
                if column in groups:
                    require(frame[column].isin(groups[column]).all(), "Unexpected group")
                else:
                    require(pd.api.types.is_numeric_dtype(frame[column]) and not pd.api.types.is_bool_dtype(frame[column])
                            and np.isfinite(frame[column].dropna()).all(), "Invalid measurement")
            for column in {"block_days", "hours", "requests", "blocks", "folds_better", "joint_folds"} & set(frame):
                require(pd.api.types.is_integer_dtype(frame[column]), "Expected integer setting or count")
            if "requests" in frame:
                require(all(r.requests == COUNTS[r.question, r.population] >= rule.SMALL for r in frame.itertuples()),
                        "Unapproved denominator")
        require(not rule.check(name, frame, TABLES), "Disclosure check failed")
    def index(name, keys):
        block = tables[name]
        require(not block.duplicated(keys).any(), "Repeated measurement")
        return block.set_index(keys).sort_index()
    columns = ["question", "population", "method"]
    scores = index("scores", columns)
    cal = index("calibration", columns + ["hours"])
    pairs = index("paired", ["question", "population", "control", "block_days"])
    decisions = index("decision", ["question"])
    require(scores.brier.between(0, 1).all() and scores.worded_brier.dropna().between(0, 1).all()
            and cal.ece.between(0, 1).all() and (cal.gap.abs() <= cal.ece + 1e-9).all(), "Score range error")
    audit = {}
    for q, pop in COUNTS:
        require((q, pop) in scores.index.droplevel(-1) and set(scores.loc[(q, pop), :].index) == set(model.MODELS),
                "Incomplete score comparison")
        panel = scores.loc[(q, pop), :]
        best = min(model.SIMPLE, key=lambda k: panel.loc[k, "brier"])
        for method in model.MODELS:
            require((q, pop, method) in cal.index.droplevel(-1)
                    and set(cal.loc[(q, pop, method), :].index) == {cb.Q_HOURS[j] for j in cb.QUESTIONS[q]},
                    "Missing calibration horizon")
        chosen = panel.loc[model.MIX]
        for control in (best, model.DEFAULT):
            reference = panel.loc[control]
            for days in (7, 14):
                key = (q, pop, control, days)
                require(key in pairs.index, "Missing matched comparison")
                r = pairs.loc[key]
                require(0 <= r.folds_better <= 8 and r.difference_low <= r.difference_high
                        and r.relative_low_pct <= r.relative_high_pct
                        and abs(r.difference - (chosen.brier - reference.brier)) <= 2e-9
                        and ((pd.isna(chosen.worded_brier) and pd.isna(r.worded_difference))
                             or abs(r.worded_difference - (chosen.worded_brier - reference.worded_brier)) <= 2e-9)
                        and abs(r.relative_pct - 100 * (chosen.brier / reference.brier - 1)) <= 2e-6,
                        "Incoherent paired measurement")
                require(r.blocks == expected_blocks(q, days), "Unexpected calendar blocks")
            contrast = pairs.loc[(q, pop, control), :]
            repeated = ["service_check", "folds_better", "difference", "relative_pct", "worded_difference"]
            require(contrast[repeated].nunique(dropna=False).eq(1).all(), "Block sensitivity changed the comparison")
        opponents = (best, model.DEFAULT)
        audit[q, pop] = dict(
            best_simple=best, joint_folds=decisions.loc[q, "joint_folds"],
            five_percent=chosen.brier <= .95 * panel.loc[best, "brier"],
            both_better_or_equal=all(chosen.brier <= panel.loc[k, "brier"] for k in opponents),
            stale_ok=panel.loc[model.LAG, "brier"] < panel.loc[model.DEFAULT, "brier"],
            service_mix_matters=chosen.brier < panel.loc[model.POOL, "brier"],
            calibration_ok=all((cal.loc[(q, pop, model.MIX), :].ece - cal.loc[(q, pop, k), :].ece).max() <= .01
                               for k in opponents))
        if pop == "initial_support":
            decision = decisions.loc[q]
            require(decision.best_simple == best and 0 <= decision.joint_folds <= 8 and
                    (decision.screen, decision.ambition) in
                    ({("descriptive", "secondary")} if q == "8h" else
                     {(s, a) for s in ("research_only", "stop") for a in ("met", "missed")}),
                    "Invalid decision panel")
            wins = [pairs.loc[(q, pop, k, 7), "folds_better"] for k in opponents]
            require(max(0, sum(wins)-8) <= decision.joint_folds <= min(wins), "Inconsistent common fold count")
    actual = _decision(audit, tables["paired"].to_dict("records")).set_index("question").sort_index()
    require(actual.equals(decisions), "Published decision does not match its comparisons")


def revision():
    def git(*args):
        return subprocess.run(["git", "--no-optional-locks", "-C", str(data.ROOT), *args], capture_output=True,
                              check=True, timeout=15, text=True).stdout.strip()
    current = git("rev-parse", "HEAD")
    require(re.fullmatch("[0-9a-f]{40}", current) and current != model.PLAN and not git("status", "--porcelain"),
            "The implementation must be separately committed and clean")
    git("merge-base", "--is-ancestor", model.PLAN, current)
    note = ":docs/product/area_mixture_plan.md"
    require(git("rev-parse", model.PLAN+note) == git("rev-parse", current+note), "The fixed plan has changed")
    return current


def receipt(folder, event, start, head, digest):
    payload = {"study": "M7", "stage": event, "start_utc": start, "plan": model.PLAN, "implementation": head,
               "input": data.TABLE_SHA, "source": digest}
    with (folder / (event+".json")).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True)


def run():
    folder = data.ROOT / "reports" / NAME
    audit = data.ROOT / "outputs" / NAME
    require(not folder.exists() and not audit.exists() and
            all(not p.is_symlink() and p.resolve().is_relative_to(data.ROOT.resolve())
                for p in (folder, audit, folder.parent, audit.parent)), "Prior receipt, unexpected destination or results")
    head, digest = revision(), identity()
    stats._verify_configuration()
    fixed = reference()
    start, clock = datetime.now(timezone.utc).strftime(CLOCK), time.perf_counter()
    audit.mkdir(parents=True, exist_ok=False)
    receipt(audit, "started", start, head, digest)
    cases = data.load_development()
    stats.pilot(cases)
    query = m5.five_minutes(cases)
    model.pilot(cases, query, prepare(cases, pilot=True))
    common.say("M7 first-window controls and area mass passed.")
    view = prepare(cases)
    masks = stats.populations(view)
    stats._check_cohorts(view, masks)
    controls = model.counts(cases, query, view)
    verify(view, masks, controls, fixed)
    receipt(audit, "controls_verified", start, head, digest)
    common.say("M7 matched all published M5 no-area simple controls. Beginning shared refits.")
    estimates, fitting = model.refit(cases, query, view, controls)
    methods = {**controls, **estimates}
    verify(view, masks, methods, fixed, refitted=True)
    tables = evaluate(view, masks, methods)
    tables["provenance"] = provenance(head, start, time.perf_counter()-clock, fitting)
    validate(tables)
    require(revision() == head and identity() == digest, "Implementation changed during the study")
    # The previous published evidence and every raw input remain untouched.
    with tempfile.TemporaryDirectory(prefix=".m7-", dir=folder.parent) as scratch:
        staged = Path(scratch) / NAME
        for key, frame in tables.items():
            output.write(frame.round(9), staged, key, spec=TABLES[key])
        written = {key: pd.read_csv(staged / f"{key}.csv") for key in tables}
        validate(written)
        require(not folder.exists(), "Destination appeared during the study")
        staged.rename(folder)
    receipt(audit, "completed", start, head, digest)
    common.say("M7 finished. Classified aggregate tables only.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, action="store_true")
    parser.parse_args(argv)
    try:
        run()
    except (Exception, SystemExit) as exc:
        frame = exc.__traceback__
        while frame.tb_next and Path(frame.tb_next.tb_frame.f_code.co_filename).name in {
                "area_mixture_study.py", "area_mixture.py"}:
            frame = frame.tb_next
        common.say(f"M7 stopped at {frame.tb_lineno} ({type(exc).__name__}). Details withheld.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
