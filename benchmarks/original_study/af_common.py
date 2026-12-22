"""Shared machinery for the A to F ablations (af_run.py, af_population.py)."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from corrected import GROUP_FEATURES, TE_COLUMNS, corrected_columns, month_grid, oof_columns, recompute_derived

AF = ROOT / "outputs" / "original_study" / "af"
REPORT = ROOT / "reports" / "original_study"
TRAIN_END = pd.Timestamp("2022-01-01")
VAL_END = pd.Timestamp("2023-01-01")
FAR = np.iinfo("int64").max
SEEDS = (42, 43, 44)

# The smallest change that removes each leak, and the stricter time-ordered alternative for the category statistics.
MINIMAL = {"target_enc": "oof", "history": "oof", "velocity": "asof", "backlog": "asof", "workload": "asof"}
TIME_ORDER = {**MINIMAL, "target_enc": "asof", "history": "asof"}
FROZEN = {**MINIMAL, "target_enc": "asof_frozen", "history": "asof_frozen"}


def study_features() -> list:
    """The 99 model inputs of the published setup. Every run uses exactly these."""
    return json.loads((AF / "march__original" / "build.json").read_text())["features"]


def restore_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Undo the text conversion af_build applied to the category columns, where the study had numbers or missing values."""
    frame["LOCATION_ZIPCODE"] = frame["LOCATION_ZIPCODE"].astype("float64")     # a numeric model input as well as a category
    for column in TE_COLUMNS:
        if column != "LOCATION_ZIPCODE":
            # In the re-issued files some district columns are numeric with gaps. The study's encoder skips a missing
            # category and falls back to the overall mean, so "nan" must be missing again, not a category of its own.
            frame[column] = frame[column].where(frame[column] != "nan")
    return frame


def load_build(name: str, features: list) -> dict:
    folder = AF / name
    info = json.loads((folder / "build.json").read_text())
    build = {"name": name, "own_features": info["features"], "all_cases": pd.read_parquet(folder / "all_cases.parquet")}
    parts = [restore_types(pd.read_parquet(folder / f"{part}.parquet")) for part in ("train", "val", "test")]
    build["sizes"] = [len(part) for part in parts]
    build["rows"] = pd.concat(parts, ignore_index=True)
    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(build["rows"][c])]
    if non_numeric:
        raise RuntimeError(f"non-numeric model inputs in {name}: {non_numeric}")
    return build


def check_reproduction(build: dict) -> dict:
    """The re-implemented category statistics must give the study's own numbers when nothing is held out."""
    rows = build["rows"]; is_train = np.arange(len(rows)) < build["sizes"][0]
    worst = {}
    for group in ("target_enc", "history"):
        mine = oof_columns(rows, is_train, is_train, group, n_folds=1)
        worst[group] = float(max(np.nanmax(np.abs(mine[c].to_numpy() - rows[c].to_numpy(dtype="float64"))) for c in mine.columns))
        if worst[group] > 1e-9:
            raise RuntimeError(f"{build['name']}: re-implemented {group} differs from the study's values by up to {worst[group]:.3g}")
    return worst


def corrected_group(build: dict, group: str, flavour: str, temporal: bool, log=print) -> pd.DataFrame:
    """Corrected columns of one group for train+val+test of a build (cached on disk)."""
    uses_cutoff = flavour == "oof" and temporal
    cache = AF / build["name"] / f"corrected_{group}_{flavour}{'_cutoff' if uses_cutoff else ''}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    rows = build["rows"]; n_train = build["sizes"][0]
    started = time.time()
    if flavour == "oof":
        is_train = np.arange(len(rows)) < n_train
        known = is_train & (rows["CLOSED_DT"] < TRAIN_END).to_numpy() if temporal else is_train
        columns = oof_columns(rows, is_train, known, group)
    else:
        grid = month_grid(rows["OPEN_DT"].min(), rows["OPEN_DT"].max())
        freeze = None
        if flavour == "asof_frozen":
            freeze = np.full(len(rows), FAR, dtype="int64"); freeze[n_train:] = TRAIN_END.value
        name = "backlog90" if (group, flavour) == ("backlog", "asof90") else group
        columns = corrected_columns(rows, rows, build["all_cases"], [name], grid, freeze)
    columns.to_parquet(cache, index=False)
    log(f"    built {group} ({flavour}{', labels cut off' if uses_cutoff else ''}) for {build['name']} in {time.time() - started:.0f}s", flush=True)
    return columns


def assemble(build: dict, spec: dict, temporal: bool) -> dict:
    """Feature tables with the chosen groups replaced by their corrected versions."""
    rows = build["rows"].copy() if spec else build["rows"]
    for group, flavour in spec.items():
        columns = corrected_group(build, group, flavour, temporal)
        if set(columns.columns) != set(GROUP_FEATURES[group]):
            raise RuntimeError(f"{group}: unexpected columns {sorted(set(columns.columns) ^ set(GROUP_FEATURES[group]))}")
        for name in columns.columns:
            rows[name] = columns[name].to_numpy()
    if spec:
        rows = recompute_derived(rows)
    bounds = np.cumsum([0] + build["sizes"])
    return {part: rows.iloc[bounds[i]:bounds[i + 1]] for i, part in enumerate(("train", "val", "test"))}


def catboost_mae(train_x, train_y, val_x, val_y, seed: int, device: str):
    """The study's CatBoost settings (scripts/09, Experiment 1)."""
    from catboost import CatBoostRegressor
    model = CatBoostRegressor(iterations=1000, depth=8, learning_rate=0.05, l2_leaf_reg=3.0, random_seed=seed, verbose=0,
                              loss_function="MAE", eval_metric="MAE", early_stopping_rounds=50, task_type=device)
    model.fit(train_x, train_y, eval_set=(val_x, val_y))
    return model


def fit_model(frames: dict, features: list, seed: int, device: str, temporal: bool):
    train, val = frames["train"], frames["val"]
    if temporal:
        # At the training date a case that had not closed yet had no label. The original keeps such cases
        # because it knows their eventual outcome.
        train = train[train["CLOSED_DT"] < TRAIN_END]
        val = val[val["CLOSED_DT"] < VAL_END]
    model = catboost_mae(train[features].fillna(0), train["resolution_days_log"], val[features].fillna(0), val["resolution_days_log"], seed, device)
    return model, len(train)


def predict_days(model, frame: pd.DataFrame, features: list) -> pd.Series:
    pred = np.clip(np.expm1(np.clip(model.predict(frame[features].fillna(0)), None, 20)), 0, None)
    return pd.Series(pred, index=frame["CASE_ENQUIRY_ID"].to_numpy())


def fit_predict(frames: dict, features: list, seed: int, device: str, temporal: bool):
    model, n_train = fit_model(frames, features, seed, device, temporal)
    return predict_days(model, frames["test"], features), n_train, int(model.get_best_iteration() or 0)


def metrics(pred: np.ndarray, actual: np.ndarray) -> dict:
    err = pred - actual; a = np.abs(err)
    return {"mae_days": float(a.mean()), "median_ae_days": float(np.median(a)), "rmse_days": float(np.sqrt(np.mean(err ** 2))),
            "bias_days": float(err.mean()), "p90_abs_error": float(np.percentile(a, 90)), "within_1d_pct": float((a <= 1).mean() * 100),
            "within_3d_pct": float((a <= 3).mean() * 100), "within_7d_pct": float((a <= 7).mean() * 100)}
