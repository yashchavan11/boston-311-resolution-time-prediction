"""Build the bundle the service runs from.

A bundle has two parts with different lifetimes.

* The **daily state**: what the City published most recently. Open cases,
  recent arrivals and closures, which requests can be answered, the
  evidence shown beside an estimate, and the closing counts of the
  counting part of the model. It is rebuilt from every new snapshot by
  this module, the same way every day.
* The **trained parts**: boosted trees and legacy curves. They are fitted
  by the training job (``b311.training``) and change only when a new model
  is promoted. A daily build copies them unchanged from the bundle in
  service.

Building as of a past moment (``as_of_time``) gives the bundle the service
would have had then. The historical simulation and the tests use that.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from b311 import holdout
from b311.asof import as_of
from b311.bundle import PREVIEW_MARKER, Bundle, invented_metadata, load_bundle, write_bundle
from b311.closure import NOTED, RESOLVED, TRANSFERRED, UNCLASSIFIED
from b311.config import (
    HEADLINE_HORIZONS, HORIZON_DAYS, SUPPORT_FULL_CASES, SUPPORT_MIN_CASES, SUPPORT_MONTH_OLD_CASES, SUPPORT_WINDOW_DAYS,
)
from b311.dataset import build_cases
from b311.features import StateTable, build_state
from b311.models import EmpiricalCurve
from b311.recipes import RECIPES, FittedModel, fit_counting, load_model
from b311.schema import NEW_SYSTEM
from b311.snapshot import DEFAULT_STORE, PROJECT_ROOT, SnapshotStore
from b311.target import outcome_frame
from b311.training import counting_inputs, fit_recipe

DEFAULT_BUNDLES = PROJECT_ROOT / "bundles"
UNSPECIFIED_NEIGHBORHOOD = "Boston (unspecified)"
KINDS_WINDOW_DAYS = 180
SUPPORTED, LIMITED, UNSUPPORTED = "supported", "limited", "unsupported"


def data_cutoff(cases: pd.DataFrame, not_after: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    """The moment the data in hand describe: the first whole minute after the newest event in the file.

    Everything in the file happened before it, so nothing published is
    left out. An earlier version took the most recent 08:30 instead. When
    the newest event in a file fell before 08:30, that silently dropped a
    whole day of events from the state. ``not_after`` (the retrieval time)
    guards against a mistyped future date in the City's file.
    """
    new = cases[cases["source_system"] == NEW_SYSTEM]
    newest = max(new["opened_at"].max(), new["closed_at"].max())
    if not_after is not None:
        newest = min(newest, pd.Timestamp(not_after))
    return newest.floor("min") + pd.Timedelta(minutes=1)


def service_options(state: StateTable, cutoff: pd.Timestamp) -> List[Dict[str, Any]]:
    """Which services get a forecast today, which get a plain count, and which get no number.

    The rule is the one evaluated in development (config.SUPPORT_*): a
    forecast needs at least 100 recent cases old enough for each of the 1-,
    3- and 7-day questions, and at least 30 cases a month old.
    """
    rows = state.service.xs(cutoff, level="cutoff")
    services = []
    for name, row in rows.iterrows():
        if name == "unknown":
            continue
        support = {int(h): int(row[f"n_{int(h)}d"]) for h in HORIZON_DAYS}
        closed = {int(h): int(row[f"k_{int(h)}d"]) for h in HORIZON_DAYS}
        enough = all(support[h] >= SUPPORT_FULL_CASES for h in HEADLINE_HORIZONS)
        month_old = support[30] >= SUPPORT_MONTH_OLD_CASES
        if enough and month_old:
            status, reason = SUPPORTED, None
            horizons = [h for h in support if support[h] >= SUPPORT_FULL_CASES]
        elif support[min(HEADLINE_HORIZONS)] >= SUPPORT_MIN_CASES:
            status, horizons = LIMITED, []
            reason = ("This issue type is too new in the City's current system for a forecast."
                      if enough else "This issue type has too few recent cases in the City's current system for a forecast.")
        else:
            status, horizons = UNSUPPORTED, []
            reason = "There are too few recent cases of this issue type in the City's current system to say anything reliable."
        # What has actually happened to recent cases, for the horizons with enough of them. Shown instead of a forecast
        # when the status is "limited". These are counts, not predictions.
        seen = [{"days": h, "closed": closed[h], "of": support[h]} for h in sorted(support) if support[h] >= SUPPORT_MIN_CASES] if status == LIMITED else []
        services.append({
            "name": str(name), "status": status, "horizons": horizons, "reason": reason, "what_happened_so_far": seen,
            "recent_cases_old_enough": {str(h): n for h, n in support.items()},
            "recent_cases_closed": {str(h): k for h, k in closed.items()},
            "days_of_history": None if pd.isna(row["history_days"]) else int(row["history_days"]),
        })
    order = {SUPPORTED: 0, LIMITED: 1, UNSUPPORTED: 2}
    return sorted(services, key=lambda s: (order[s["status"]], s["name"]))


LIMITED_BY_CHECK = "In the last accuracy check, forecasts for this issue type were too far from what happened."
NO_FORECAST_RELEASED = "No forecast is shown yet, because the model did not pass its accuracy check."


def apply_policy(services: List[Dict[str, Any]], policy: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply what the final evaluation and the operator decided to the list of issue types.

    The support rule says which issue types have enough history. The
    policy can only take forecasts away, never add them:

    ``forecasts_released``    false means no issue type gets a forecast;
    ``limited_services``      issue types that get counts instead of a forecast, with the reason shown;
    ``longest_horizon_days``  horizons beyond it are not shown.

    An issue type the support rule already holds back is left as it is.
    """
    if not policy:
        return services
    released = bool(policy.get("forecasts_released", True))
    held_back = dict(policy.get("limited_services") or {})
    longest = int(policy.get("longest_horizon_days") or max(int(h) for h in HORIZON_DAYS))
    out = []
    for entry in services:
        entry = dict(entry)
        if entry["status"] == SUPPORTED and (not released or entry["name"] in held_back):
            support = {int(h): int(n) for h, n in entry["recent_cases_old_enough"].items()}
            closed = {int(h): int(k) for h, k in entry["recent_cases_closed"].items()}
            entry.update(status=LIMITED, horizons=[], reason=(held_back.get(entry["name"]) or LIMITED_BY_CHECK) if released else NO_FORECAST_RELEASED,
                         what_happened_so_far=[{"days": h, "closed": closed[h], "of": support[h]} for h in sorted(support) if support[h] >= SUPPORT_MIN_CASES],
                         held_back_by_policy=True)
        elif entry["status"] == SUPPORTED:
            entry["horizons"] = [h for h in entry["horizons"] if int(h) <= longest]
        out.append(entry)
    order = {SUPPORTED: 0, LIMITED: 1, UNSUPPORTED: 2}
    return sorted(out, key=lambda s: (order[s["status"]], s["name"]))


def evaluation_summary(report: Dict[str, Any], by_horizon: pd.DataFrame, policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """What the methodology page shows about accuracy, built from the final evaluation's own report."""
    chosen, reference, baseline = report["candidate"], report["reference"], report["no_skill_baseline"]
    released = report["decision"].get("release")
    cohort = report["cohorts"]["7"] if "7" in report["cohorts"] else report["cohorts"][7]
    numbers = report["summary"]
    answered = by_horizon[by_horizon["group"] == "answered requests"]

    def cell(model: str, days: int, column: str):
        rows = answered[(answered["model"] == model) & (answered["horizon_days"] == days)]
        return None if rows.empty or pd.isna(rows[column].iloc[0]) else float(rows[column].iloc[0])

    horizons = []
    for days in (1, 3, 7, 14):
        scored = cell(chosen, days, "scored")
        if scored:
            horizons.append({"h": f"{days} day" + ("" if days == 1 else "s"), "n": f"{int(scored):,}", "closed": f"{100 * cell(chosen, days, 'share_closed'):.1f}%",
                             "said": f"{100 * cell(chosen, days, 'average_forecast'):.1f}%", "score": f"{cell(chosen, days, 'brier'):.3f}",
                             "simple": f"{cell(reference, days, 'brier'):.3f}", "nothing": f"{cell(baseline, days, 'brier'):.3f}"})
    held_back = sorted((policy or {}).get("limited_services") or report["decision"].get("services_released_as_limited") or [])
    limits = [f"Checked once, on {cohort['requests']:,} requests opened from {str(report['reserved_start'])[:10]} that were never used to build or choose the model. "
              "It is one month of the year, around Thanksgiving."]
    if held_back:
        limits.append("Held back after the check, because the forecasts were more than 10 points from what happened: " + ", ".join(held_back) + ". These show counts only.")
    limits.append("The 30-day figure could not be checked on those requests, because none was 30 days old. It is checked on 20 January 2027.")
    limits.append("Issue types with fewer than 200 requests in the check were not judged one by one.")
    return {
        "summary": (f"Accuracy was measured once, on requests set aside in advance. On the {numbers[chosen]['answered_scored']:,} requests the site would have answered, "
                    f"the released model scored {numbers[released or chosen]['primary_answered']:.3f}, a simple count per issue type {numbers[reference]['primary_answered']:.3f}, "
                    f"and a forecast that knows nothing about the request {numbers[baseline]['primary_answered']:.3f}. Lower is better."),
        "tables": [{"caption": "Forecast against what happened, by horizon (requests the site answers)",
                    "columns": [{"key": "h", "label": "Closed within"}, {"key": "n", "label": "Requests", "num": True}, {"key": "closed", "label": "Share that closed", "num": True},
                                {"key": "said", "label": "Average forecast", "num": True}, {"key": "score", "label": "Score: this model", "num": True},
                                {"key": "simple", "label": "Simple count", "num": True}, {"key": "nothing", "label": "Knows nothing", "num": True}],
                    "rows": horizons}],
        "known_limits": limits,
        "evaluated": {"run_number": report.get("run_number"), "code_commit": (report.get("code") or {}).get("commit"), "snapshot_id": report.get("snapshot_id"),
                      "released": released, "share_of_requests_answered": round(float(report["criteria"][chosen]["R6"]["value"]), 4)},
    }


def closure_kinds(view: pd.DataFrame, cutoff: pd.Timestamp) -> Dict[str, Dict[str, Any]]:
    """Among cases closed in the last 180 days, how each service's closures were recorded."""
    recent = view[view["is_closed"].astype(bool) & (view["closed_at"] >= cutoff - pd.Timedelta(days=KINDS_WINDOW_DAYS))]
    table = pd.crosstab(recent["service_raw"].astype("object"), recent["closure_class"].astype(str))
    out = {}
    for service, row in table.iterrows():
        total = int(row.sum())
        if total < SUPPORT_MIN_CASES:
            continue
        out[str(service)] = {
            "closed_cases": total,
            "resolved": round(float(row.get(RESOLVED, 0)) / total, 4),
            "noted": round(float(row.get(NOTED, 0)) / total, 4),
            "transferred": round(float(row.get(TRANSFERRED, 0)) / total, 4),
            "not_stated": round(float(row.get(UNCLASSIFIED, 0)) / total, 4),
            "window_days": KINDS_WINDOW_DAYS,
        }
    return out


def service_evidence(view: pd.DataFrame, state: StateTable, cutoff: pd.Timestamp) -> Dict[str, Dict[str, Any]]:
    rows = state.service.xs(cutoff, level="cutoff")
    grouped = view.groupby(view["service_raw"].astype("object"))["opened_at"].agg(["size", "min"])
    out = {}
    for service, row in rows.iterrows():
        if service not in grouped.index:
            continue
        out[str(service)] = {
            "cases_on_record": int(grouped.at[service, "size"]),
            "on_record_since": grouped.at[service, "min"].strftime("%d %b %Y").lstrip("0"),
            "opened_last_28_days": int(row["opened_28d"]),
            "open_now": int(row["open_now"]),
        }
    return out


def legacy_payload(curve: EmpiricalCurve) -> Dict[str, Any]:
    return {"overall": {"closed": [float(v) for v in curve.overall_closed], "competing": [float(v) for v in curve.overall_competing]},
            "services": {str(k): {"closed": [float(v) for v in curve.hazards_closed[k]], "competing": [float(v) for v in curve.hazards_competing[k]]}
                         for k in sorted(curve.hazards_closed)}}


def legacy_from_payload(payload: Dict[str, Any]) -> EmpiricalCurve:
    import numpy as np
    curve = EmpiricalCurve(group_column="service")
    curve.overall_closed = np.asarray(payload["overall"]["closed"], dtype="float64"); curve.overall_competing = np.asarray(payload["overall"]["competing"], dtype="float64")
    for name, entry in payload["services"].items():
        curve.hazards_closed[name] = np.asarray(entry["closed"], dtype="float64"); curve.hazards_competing[name] = np.asarray(entry["competing"], dtype="float64")
    return curve


def build_bundle(
    cases: pd.DataFrame,
    out_dir: Path,
    *,
    model_version: str,
    recipe: Optional[str] = None,
    trained: Optional[FittedModel] = None,
    carry_from: Optional[Bundle] = None,
    as_of_time: Optional[pd.Timestamp] = None,
    retrieved_at: Optional[pd.Timestamp] = None,
    evaluation: Optional[Dict[str, Any]] = None,
    provenance: Optional[Dict[str, Any]] = None,
    created_at_utc: Optional[str] = None,
    policy: Optional[Dict[str, Any]] = None,
    open_requests: bool = False,
) -> Dict[str, Any]:
    """Build a bundle from a normalised case table (new-system rows are used).

    The private remaining-time table is opt-in for the marked invented city
    only. Scheduled builds, retraining and ordinary refreshes omit it.

    ``policy`` is what the final evaluation and the operator decided about
    what may be shown (see ``apply_policy``). A daily build that is given
    none keeps the policy of the bundle it continues.

    Without ``as_of_time`` the bundle describes the data in hand, up to
    just after its newest event (never later than ``retrieved_at``, Boston
    local time, when given). With it, the bundle is what the service would
    have held at that moment.

    The trained parts come from ``trained`` (a model just fitted by the
    training job) or are copied from ``carry_from`` (the bundle in
    service). A recipe with a counting part only needs neither.
    """
    provenance = dict(provenance or {})
    if type(open_requests) is not bool or PREVIEW_MARKER in provenance:
        raise ValueError("Invalid invented preview settings")
    if "example_history" in provenance and provenance["example_history"] is not True:
        raise ValueError("Invalid example provenance")
    if carry_from is not None:
        prior = carry_from.manifest.get("provenance") or {}
        if prior.get("example_history") is True or prior.get(PREVIEW_MARKER) is True:
            provenance["example_history"] = True
    if open_requests:
        # The frame marker can survive joins or slicing. Check each row's
        # source as well as the explicit opt-in at the fixture and assembly.
        # Never propagate the marker or the private curves from another bundle.
        provenance[PREVIEW_MARKER] = True
        if (cases.attrs.get(PREVIEW_MARKER) is not True or trained is not None or carry_from is not None
                or not invented_metadata(model_version, recipe, provenance)
                or not {"source_system", "source_file"} <= set(cases)
                or not cases["source_system"].eq(NEW_SYSTEM).fillna(False).all()
                or not cases["source_file"].eq(PREVIEW_MARKER).fillna(False).all()):
            raise ValueError("Open-request curves are restricted to the invented preview")

    if trained is not None:
        recipe = trained.recipe.name
    elif carry_from is not None:
        recipe = recipe or carry_from.recipe
        if recipe != carry_from.recipe:
            raise ValueError("a daily build cannot change the recipe of the bundle it continues")
    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe!r}")
    spec = RECIPES[recipe]
    new = cases[cases["source_system"] == NEW_SYSTEM]
    if len(new) == 0:
        raise ValueError("no new-system cases to build from")
    cutoff = pd.Timestamp(as_of_time) if as_of_time is not None else data_cutoff(cases, retrieved_at)
    valid_until = cutoff
    view = as_of(new, cutoff).reset_index(drop=True)
    if len(view) == 0:
        raise ValueError("no cases before the data cutoff")
    state = build_state(view, [cutoff], valid_until=valid_until)

    # Trained parts: taken as they are.
    trees_text = trees_meta = legacy = None
    legacy_curve = None
    if spec.trees is not None:
        if trained is not None and trained.trees is not None:
            trees_text, trees_meta = trained.trees_payload()
        elif carry_from is not None and carry_from.trees_text is not None:
            trees_text, trees_meta = carry_from.trees_text, carry_from.manifest.get("trees")
        else:
            raise ValueError(f"recipe {recipe} needs trained trees: pass a fitted model or the bundle to continue")
    if spec.counting == "slot_translated":
        if trained is not None and getattr(trained, "legacy_curve", None) is not None:
            legacy_curve = trained.legacy_curve
        elif carry_from is not None and carry_from.legacy is not None:
            legacy_curve = legacy_from_payload(carry_from.legacy)
        else:
            raise ValueError(f"recipe {recipe} needs legacy curves: pass a fitted model or the bundle to continue")
        legacy = legacy_payload(legacy_curve)

    # Counting part: recounted from this snapshot.
    curves = None
    if spec.counting is not None:
        counting = fit_counting(spec.counting, counting_inputs(view), outcome_frame(view, cutoff).reset_index(drop=True), legacy_curve)
        curves = FittedModel(spec, counting, None).counting_payload()

    neighborhoods = sorted(n for n in view["neighborhood"].dropna().astype(str).unique() if n != UNSPECIFIED_NEIGHBORHOOD)
    if policy is None and carry_from is not None:
        policy = carry_from.options.get("release_policy")
    if policy and policy.get("released_recipe") and policy["released_recipe"] != recipe:
        raise ValueError(f"the release policy is for recipe {policy['released_recipe']!r}, and this bundle would be {recipe!r}")
    services = apply_policy(service_options(state, cutoff), policy)
    kinds = closure_kinds(view, cutoff)
    for entry in services:
        entry["closure_kinds"] = kinds.get(entry["name"])
    options = {"services": services, "neighborhoods": neighborhoods, "horizons_days": [int(h) for h in HORIZON_DAYS],
               "support_rule": {"cases_for_a_forecast": SUPPORT_FULL_CASES, "cases_for_a_count": SUPPORT_MIN_CASES,
                                "month_old_cases": SUPPORT_MONTH_OLD_CASES, "window_days": SUPPORT_WINDOW_DAYS},
               "release_policy": policy}
    if carry_from is not None and trained is None:
        for key in ("trained_as_of", "training", "legacy_cases"):
            if key in carry_from.manifest.get("provenance", {}):
                provenance.setdefault(key, carry_from.manifest["provenance"][key])
    provenance.setdefault("counted_from", f"{view['opened_at'].min():%d %b %Y} to {cutoff:%d %b %Y}")
    provenance.setdefault("cases_counted", int(len(view)))
    if evaluation is None:
        evaluation = carry_from.evaluation if carry_from is not None else {}
    open_numbers = None
    if open_requests:
        from b311 import open_method

        types = [s["name"] for s in services if s["status"] == SUPPORTED and s["name"] not in open_method.WITHOUT_ESTIMATE]
        if types:
            try:
                numbers = open_method.build(new, cutoff, types=types)
                open_method.OpenMethod(numbers)
                open_numbers = numbers
            except Exception as exc:  # An unavailable preview must leave the filing path usable.
                provenance["open_requests"] = f"not built: {type(exc).__name__}"
    manifest = write_bundle(
        Path(out_dir), model_version=model_version, recipe=recipe, state=state, options=options,
        evidence=service_evidence(view, state, cutoff), evaluation=evaluation, provenance=provenance,
        curves=curves, trees_text=trees_text, trees_meta=trees_meta, legacy=legacy,
        open_requests=open_numbers, created_at_utc=created_at_utc,
    )
    # A bundle that cannot be loaded and used must never be handed on.
    loaded = load_bundle(Path(out_dir))
    load_model(loaded.recipe, loaded.curves, loaded.trees_text, loaded.manifest.get("trees"))
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build a service bundle from a snapshot.")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--snapshot", help="snapshot id (default: LATEST)")
    parser.add_argument("--out", type=Path, default=DEFAULT_BUNDLES / "current")
    parser.add_argument("--recipe", default="service_curve_daily", choices=sorted(RECIPES))
    parser.add_argument("--model-version", help="default: <recipe>-<snapshot id>")
    parser.add_argument("--carry-from", type=Path, help="bundle whose trained parts are copied unchanged (a daily build)")
    parser.add_argument("--train", action="store_true", help="fit the trained parts now instead of copying them")
    parser.add_argument("--evaluation", type=Path, help="JSON file with the evaluation summary to embed")
    args = parser.parse_args(argv)
    store = SnapshotStore(args.store)
    manifest = store.load_manifest(args.snapshot)
    needs_legacy = RECIPES[args.recipe].needs_legacy and args.train
    cases, build = build_cases(store, manifest["snapshot_id"], sources=None if needs_legacy else ["new_system"], log=lambda _m: None)
    holdout.require_unlocked(data_cutoff(cases), "python -m b311.release", holdout.UNLOCK_LOG)
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8")) if args.evaluation else None
    provenance = {"snapshot_id": manifest["snapshot_id"], "snapshot_content_hash": manifest["content_hash"],
                  "records_hash": build["records_hash"], "build_id": build["build_id"]}
    trained = None
    if args.train:
        trained, info = fit_recipe(args.recipe, cases, data_cutoff(cases))
        provenance.update(trained_as_of=info["trained_as_of"], training=info)
    written = build_bundle(
        cases, args.out, model_version=args.model_version or f"{args.recipe}-{manifest['snapshot_id']}", recipe=args.recipe, trained=trained,
        carry_from=load_bundle(args.carry_from) if args.carry_from else None, evaluation=evaluation, provenance=provenance,
    )
    print(f"bundle {written['model_version']} ({written['recipe']}) written to {args.out}; data cutoff {written['data_cutoff']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
