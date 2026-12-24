"""M2. Development-only combination on four forecast horizons. No fitting on later outcomes."""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.optimize import minimize

from b311.asof import cutoff_to_utc
from b311.target import BIN_EDGES_DAYS
from benchmarks.new_modeling import maturity_data as source
from benchmarks.new_modeling.maturity import FOLDS
from benchmarks.new_modeling.maturity_replay import HOURS, HOUR, Study, require

PLAN = "6d20f300172cefcd77539ef8a8c3d53481e7e66e"
CACHE_SHA = "80e140bb20c261ef01bdeda4b7df53b01ca6b00c66c6d83be5021887f6e46274"
ORIGINAL = {"service": "service_curve_daily", "slot": "curve_daily_time_slot",
            "trees": "gbm_joint_flag", "incumbent": "blend_slot_curve_joint_gbm"}
CLOCK = "day_kind_part_neighborhood"
AREA = "slot_neighborhood_recent"
BASES = ("trees", CLOCK, AREA, "service_recent")
QUESTIONS = {"primary": (1, 2, 3), "8h": (0,)}
CANDIDATES = ("clock_blend", "area_blend", "prior_windows")
Q_HOURS = HOURS[:4]


def check_curves(p: np.ndarray) -> None:
    require(p.ndim == 2 and p.shape[1] == 4 and np.isfinite(p).all() and
            (p >= 0).all() and (p <= 1).all() and (np.diff(p, axis=1) >= -1e-12).all(),
            "Invalid development curve")


def aligned_cache(table: pd.DataFrame, view: Study) -> dict:
    """Require exact positions and fold membership before comparing the cached predictions."""
    require(set(table) == {"model", "row", "fold", "cif"} and set(table.model) == set(ORIGINAL.values())
            and pd.api.types.is_integer_dtype(table.row), "Mismatched development cache schema")
    fold = np.full(len(view.rows), "", dtype=object)
    for window in FOLDS:
        inside = (view.dates >= window.train_cutoff) & (view.dates < window.test_end)
        fold[inside] = window.name
    require((fold != "").all(), "Outside study folds")
    columns = [BIN_EDGES_DAYS.index(h / 24) for h in Q_HOURS]
    curves = {}
    for name, model in ORIGINAL.items():
        part = table[table.model == model].sort_values("row")
        require(part.row.is_unique and np.array_equal(part.row.to_numpy(), view.rows)
                and np.array_equal(part.fold.to_numpy(), fold), "Mismatched forecast positions or dates")
        full = np.stack(part.cif).astype(float)
        require(full.shape == (len(view.rows), len(BIN_EDGES_DAYS)) and np.isfinite(full).all()
                and np.all(np.diff(full, axis=1) >= -1e-7), "Invalid cache curve")
        curves[name] = full[:, columns]
        check_curves(curves[name])
    require(np.allclose((curves["slot"] + curves["trees"]) * 0.5, curves["incumbent"], rtol=0, atol=1e-7),
            "Cache does not reconstruct the champion")
    return curves


def load_cache(view: Study) -> dict:
    # Deliberately no path argument, glob, search or rebuild.
    path = source.DEFAULT_DATA.parent / "outputs/experiments/e4_strategies/predictions.parquet"
    stamp = path.stat()
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == CACHE_SHA, "Unknown development cache")
    data = ds.dataset(path, format="parquet")
    projection = data.to_table(columns=["model", "row", "fold", "cif"], use_threads=False,
                               filter=ds.field("model").isin(list(ORIGINAL.values())))
    after = path.stat()
    require((stamp.st_size, stamp.st_mtime_ns, stamp.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino),
            "Cache changed during scan")
    return aligned_cache(projection.to_pandas(ignore_metadata=True), view)


def isotonic(p):
    """Unweighted least-squares projection via the max-min formula on four columns."""
    p = np.asarray(p, dtype=float)
    require(p.ndim == 2 and p.shape[1] == 4 and np.isfinite(p).all()
            and ((0 <= p) & (p <= 1)).all(), "Invalid projection input")
    av = {(j, k): p[:, j:k + 1].mean(axis=1) for j in range(4) for k in range(j, 4)}
    result = np.column_stack([
        np.maximum.reduce([np.minimum.reduce([av[j, k] for k in range(i, 4)]) for j in range(i + 1)])
        for i in range(4)])
    check_curves(result)
    return result


def fixed(curves: dict, clock: bool = True) -> np.ndarray:
    counts = curves[AREA].copy()
    if clock:
        counts[:, :2] = curves[CLOCK][:, :2]
    return isotonic((curves["trees"] + counts) / 2)


def weights(x: np.ndarray, y: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Fit simplex weights to past out-of-fold errors, regularized towards the fixed blend."""
    require(x.shape == (*y.shape, len(BASES)) and y.ndim == 2
            and np.isin(y, [0, 1]).all() and np.isfinite(x).all(), "Incomplete calibration window")
    if len(y) < 2000:
        return prior.copy()
    x, y = x.reshape(-1, len(BASES)), y.reshape(-1)
    penalty = .0005
    hessian = x.T @ x / len(y) + penalty * np.eye(len(BASES))
    rhs = x.T @ y / len(y) + penalty * prior
    # The constant term does not depend on the mix. Scaling helps the optimizer on near-identical experts.
    fit = minimize(lambda w: 1000 * (w @ hessian @ w - 2 * rhs @ w), prior,
                   jac=lambda w: 2000 * (hessian @ w - rhs), method="SLSQP",
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)},
                   bounds=[(0, 1)] * len(prior), options={"ftol": 1e-11, "maxiter": 200})
    require(fit.success and np.isfinite(fit.x).all() and abs(fit.x.sum() - 1) < 1e-7, "Weight fit failed")
    w = np.clip(fit.x, 0, 1)
    return w / w.sum()


def stacked(view: Study, curves: dict) -> np.ndarray:
    x = np.stack([curves[k] for k in BASES], axis=2)
    require(x.shape == (len(view.rows), 4, 4), "Expert alignment failed")
    opened = view.opened[view.rows]
    prediction = np.full((len(opened), 4), np.nan)
    for fold in FOLDS:
        ask = ((view.dates >= fold.train_cutoff) & (view.dates < fold.test_end)).to_numpy()
        if not ask.any():
            continue
        # A Monday midnight forecast cannot use a Monday morning publication.
        last = cutoff_to_utc(fold.train_cutoff - pd.Timedelta(hours=15, minutes=30)).value
        for q, cols in QUESTIONS.items():
            past = view.supported & ((opened + Q_HOURS[max(cols)] * HOUR) < last)
            require(not (past & ask).any(), "Calibration leaked into the forecast period")
            prior = np.array([.5, .5, 0, 0]) if q == "8h" else np.array([.5, 0, .5, 0])
            w = weights(x[past][:, cols, :], view.labels[past][:, cols], prior)
            prediction[np.ix_(ask, cols)] = x[ask][:, cols, :] @ w
    return isotonic(np.clip(prediction, 0, 1))


def all_methods(view: Study, controls: dict, cached: dict) -> dict:
    curves = {k: v[:, :4] for k, v in controls.items()}
    for k in ("service", "slot"):
        require(np.allclose(curves[k], cached[k], rtol=0, atol=1e-6),
                "E4 probabilities disagree with the filing-time reconstruction")
    curves.update(trees=cached["trees"], incumbent=cached["incumbent"])
    curves.update(clock_blend=fixed(curves), area_blend=fixed(curves, False), prior_windows=stacked(view, curves))
    for c in curves.values():
        check_curves(c)
    return curves
