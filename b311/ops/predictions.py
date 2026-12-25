"""Forecasts for real cases, stored so that they can never be changed afterwards.

This is the evaluation stream. It has nothing to do with people trying
the web form: a visitor's click is not a 311 case and never gets a label.
Where a matching bundle is retained, the case gets a model diagnostic
using the writer's last recorded selection at opening. A failed upload,
a fallback or an operator rollback can change what was actually served.
This log uses exact times and recorded area, unlike the resident default.

How a forecast is labelled (``kind``)
-------------------------------------
The City exports once a day, so a case is first seen hours after it was
opened, and most quick cases are already closed by then.

``before_outcome_known``
    The case was still open when first seen. The forecast was written
    down before anyone, this pipeline included, could know how it ended.
``outcome_already_recorded``
    The case was already closed when first seen. The forecast still comes
    from a bundle built before the case was opened, so it cannot depend on
    the outcome, but it was written down afterwards. It is reported
    separately. Leaving these cases out would keep only the slow ones.
``replay``
    No bundle from that time exists (the case predates monitoring, or a
    refresh was missed). The state is rebuilt from a later snapshot as it
    would have been. Useful, and never called a live forecast.

Each run's forecasts go into one file that is written once. An index
records every file with its hash, and a case that already has a forecast
under the same model is never given another.

Because the log is never rewritten, each forecast keeps more than the five
chances the page shows: the whole closing curve on the model's time grid
(``closing_curve``), and the time of the newest event in the City file that
first showed the case (``first_seen_data_end``), which is what was known
when the forecast was written. Together they answer questions nobody asked
at the time, such as the chance of closing by a horizon *given* that the
case was still open when it was first seen (see ``scoring.conditional_check``).
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from b311.bundle import Bundle
from b311.config import HORIZON_DAYS
from b311.features import feature_names
from b311.ops.store import OpsStore, iso, sha256_bytes
from b311.serving.predictor import Predictor

BEFORE_OUTCOME = "before_outcome_known"
AFTER_OUTCOME = "outcome_already_recorded"
REPLAY = "replay"
INDEX = "predictions/index.jsonl"
PROBABILITY_COLUMNS = [f"closed_within_{int(h)}d" for h in HORIZON_DAYS]
COLUMNS = ["match_key", "kind", "service", "neighborhood", "opened_at", "first_seen_at_utc", "predicted_at_utc", "status", *PROBABILITY_COLUMNS,
           "typical_days", "range_low_days", "range_high_days", "data_age_hours", "model_version", "recipe", "bundle_id", "bundle_manifest_sha256",
           "bundle_data_cutoff", "inputs_version", "first_seen_snapshot", "first_seen_data_end", "closing_curve"]


def inputs_version() -> str:
    """Identify changes in feature meanings, model logic, timeline and display policy too."""
    from b311.serving.identity import serving_digest
    return sha256_bytes((",".join(feature_names()) + "\n" + serving_digest()).encode("utf-8"))


def forecast_cases(new_cases: pd.DataFrame, bundle: Bundle, *, kind_if_open: str, snapshot_id: str, seen_at_utc: pd.Timestamp,
                   predicted_at_utc: pd.Timestamp, predictor: Optional[Predictor] = None, data_end: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Forecast newly seen cases with one bundle. ``new_cases`` are rows returned by ``registry.reconcile``.

    ``data_end`` is the time of the newest event in the snapshot that first showed these cases (Boston time).
    """
    if len(new_cases) == 0:
        return pd.DataFrame(columns=COLUMNS)
    predictor = predictor or Predictor(bundle)
    requests = pd.DataFrame({
        "service": new_cases["service_raw"].astype("object").where(new_cases["service_raw"].notna(), "unknown").to_numpy(),
        "neighborhood": new_cases["neighborhood"].astype("object").where(new_cases["neighborhood"].notna(), None).to_numpy(),
        "opened_at": pd.to_datetime(new_cases["opened_at"]).to_numpy(),
    })
    table = predictor.forecast(requests, with_curves=True)
    closed = new_cases["is_closed"].astype(bool).to_numpy()
    out = pd.DataFrame({
        "match_key": new_cases["match_key"].to_numpy(),
        "kind": np.where(closed & (kind_if_open == BEFORE_OUTCOME), AFTER_OUTCOME, kind_if_open),
        "service": requests["service"].to_numpy(), "neighborhood": requests["neighborhood"].to_numpy(), "opened_at": requests["opened_at"].to_numpy(),
        "first_seen_at_utc": pd.Timestamp(seen_at_utc), "predicted_at_utc": pd.Timestamp(predicted_at_utc), "status": table["status"].to_numpy(),
    })
    for column in PROBABILITY_COLUMNS + ["typical_days", "range_low_days", "range_high_days", "data_age_hours"]:
        out[column] = table[column].to_numpy(dtype="float64")
    out["model_version"] = bundle.model_version; out["recipe"] = bundle.recipe; out["bundle_id"] = bundle.bundle_id
    out["bundle_manifest_sha256"] = bundle.manifest_sha256; out["bundle_data_cutoff"] = bundle.data_cutoff
    out["inputs_version"] = inputs_version(); out["first_seen_snapshot"] = snapshot_id
    out["first_seen_data_end"] = pd.Timestamp(data_end) if data_end is not None else pd.NaT
    # The whole curve, for requests that got a forecast. A request the product declined keeps none.
    answered = (table["status"] == "supported").to_numpy()
    out["closing_curve"] = [np.asarray(curve, dtype="float32") if kept and curve is not None else None for curve, kept in zip(table["cif"], answered)]
    return out[COLUMNS]


def read_all(store: OpsStore, verify: bool = False) -> pd.DataFrame:
    """Every stored forecast. With ``verify`` each file is checked against the hash recorded when it was written."""
    frames = []
    for entry in store.read_lines(INDEX):
        path = store.path(entry["file"])
        data = path.read_bytes()
        if verify and sha256_bytes(data) != entry["sha256"]:
            raise ValueError(f"{entry['file']} has been altered since it was written")
        frames.append(pd.read_parquet(io.BytesIO(data)))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)


def append(store: OpsStore, forecasts: pd.DataFrame, run_id: str) -> Dict[str, Any]:
    """Store a run's forecasts. A case that already has a forecast from the same model is skipped, never replaced."""
    existing = read_all(store, verify=True)
    skipped = 0
    if len(existing) and len(forecasts):
        seen = set(zip(existing["match_key"], existing["model_version"]))
        keep = np.array([(k, v) not in seen for k, v in zip(forecasts["match_key"], forecasts["model_version"])], dtype=bool)
        skipped = int((~keep).sum())
        forecasts = forecasts[keep]
    forecasts = forecasts.drop_duplicates(["match_key", "model_version"], keep="first").reset_index(drop=True)
    summary = {"stored": int(len(forecasts)), "skipped_already_forecast": skipped,
               "by_kind": {str(k): int(v) for k, v in forecasts["kind"].value_counts().items()} if len(forecasts) else {},
               "by_status": {str(k): int(v) for k, v in forecasts["status"].value_counts().items()} if len(forecasts) else {}}
    if len(forecasts) == 0:
        return summary
    buffer = io.BytesIO()
    forecasts.to_parquet(buffer, index=False)
    data = buffer.getvalue()
    relative = f"predictions/{run_id}.parquet"
    store.write_once(relative, data)
    # A storage index needs file integrity, not small status or intake partitions.
    store.append_line(INDEX, {"file": relative, "sha256": sha256_bytes(data), "run_id": run_id,
                              "written_at_utc": iso(store.clock())})
    summary["file"] = relative
    return summary
