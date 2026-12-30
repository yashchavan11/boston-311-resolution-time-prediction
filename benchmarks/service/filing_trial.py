"""Exercise a filing refresh with generated histories and an isolated object store.

No reader URL, City source, production bundle or service identity is accepted.
A real publication must enforce its own signed source and authorization checks.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deploy.reader import filing as reader

UTC = timezone.utc
NOW = datetime(2026, 10, 21, 19, 30, tzinfo=UTC)
SCOPE = "generated-filing-trial-v1"
WINDOW = 425
STATES = {"never", "before", "after", "marker"}
# Independent Linux, Windows and two private task runs agreed on these synthetic bytes.
EXPECTED = "3b55c81a716ff14d026b574d21b04ebf573bcb32c3341b5225548d6316e18361"


class Rejected(ValueError):
    """Deliberately content-free, including during negative tests."""


def require(ok):
    if not ok:
        raise Rejected("Filing trial validation failed")


def canonical(obj):
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def eligible(info):
    from b311.serving.predictor import SUPPORTED
    if not info or info["status"] != SUPPORTED or info.get("held_back_by_policy"):
        return False
    if not {1, 3, 7} <= set(info["horizons"]):
        return False
    for horizon in ("1", "3", "7"):
        total = info["recent_cases_old_enough"][horizon]
        yes = info["recent_cases_closed"][horizon]
        require(type(total) is type(yes) is int and 0 <= yes <= total)
        if total < 100 or min(yes, total - yes) < 11:
            return False
    return info["recent_cases_old_enough"]["30"] >= 30


def token(projected, shares):
    from b311.serving.predictor import SUPPORTED
    answer = projected["answer"]
    if projected["status"] != SUPPORTED or answer["kind"] == "no_estimate":
        require(projected["estimate"] is None and not answer.get("shown") and not answer.get("stated"))
        return "x"
    require(answer["kind"] == "new_request" and projected["estimate"] is not None)
    duration, frequency = answer.get("shown"), answer.get("stated")
    require((duration is None) != (frequency is None))
    if duration is not None:
        return {"hour": "h", "day": "d", "week": "w"}[duration["unit"]] + str(duration["count"])
    return f"f{frequency['within_days']}-{shares[frequency['text']]}"


def build_fixture(folder, *, include_history=False):
    """Train a fresh, short-run version of the approved recipe. No fitted objects leave scratch."""
    import pandas as pd
    from b311.bundle import load_bundle
    from b311.release import build_bundle
    from b311.serving.predictor import load_floor
    from b311.training import fit_recipe
    from tests.synthetic import history_rows, stamp
    from tests.worlds import two_system_world

    start = "2026-06-03 10:00:00"
    cutoff = pd.Timestamp("2026-10-21 15:00")
    floor = load_floor()
    require(floor["released_recipe"] == "blend_slot_curve_joint_gbm" and floor["forecasts_released"])
    require(reader.HELD in floor["limited_services"])
    policy = {key: floor[key] for key in ("forecasts_released", "released_recipe", "longest_horizon_days")}
    policy.update(limited_services=dict.fromkeys(floor["limited_services"]),
                  horizon_notes={str(d): "Independent review pending" for d in floor["labelled_horizons"]})
    extra = []
    for index, name in enumerate(reader.SERVICES):
        rows = history_rows(start=start, days=140, service=name, id_base=(index + 1) * 1_000_000)
        # Provide genuine early and late outcomes in the invented comparison.
        for d in range(140):
            rows[6 * d]["close_date"] = stamp(pd.Timestamp(start) + pd.Timedelta(days=d, hours=4 + index % 10))
        extra.extend(rows)
    history = two_system_world(folder / "generated", new_start=start, new_days=140, extra_new_rows=extra)
    trained, meta = fit_recipe(floor["released_recipe"], history, cutoff, n_rounds=5)
    build_bundle(history, folder / "release", model_version="local-example", trained=trained,
                 as_of_time=cutoff, provenance={"trained_as_of": meta["trained_as_of"], "snapshot_id": "invented",
                                               "example_history": True},
                 policy=policy, evaluation={"summary": "Invented offline filing rehearsal"},
                 created_at_utc="2026-10-21T19:00:00Z")
    bundle = load_bundle(folder / "release")
    return (bundle, history) if include_history else bundle


def render_fixture(bundle, *, now=NOW):
    """Use the application forecast and projection, then validate the same bytes as the deployed reader."""
    import pandas as pd
    from b311.asof import cutoff_to_utc
    from b311.serving import display, filing
    from b311.serving.identity import data_origin
    from b311.serving.predictor import Predictor, release_check

    require(data_origin(bundle) == "example" and bundle.open_requests is None)
    require(bundle.recipe == "blend_slot_curve_joint_gbm")
    policy = filing.load_display_checks()
    require(set(policy["typical_duration"]) == set(reader.DURATIONS))
    require(set(policy["share_sentence"]) == set(reader.FREQUENCIES))
    regular = Predictor(bundle)
    release_check(regular)
    cutoff = cutoff_to_utc(pd.Timestamp(bundle.data_cutoff)).to_pydatetime()
    end = cutoff + reader.MAX_AGE - timedelta(minutes=5)
    require(now.utcoffset() == timedelta(0) and end - now == WINDOW * reader.STEP)
    names = [name for name in reader.SERVICES if name != reader.HELD
             and name not in bundle.options["release_policy"]["limited_services"]
             and eligible(regular.services.get(name))]
    require(names)
    steps = pd.date_range(now, end, freq="5min", inclusive="left").tz_convert("America/New_York").tz_localize(None)
    require(len(steps) == WINDOW and steps.is_unique)
    frame = pd.MultiIndex.from_product([steps, names], names=["opened_at", "service"]).to_frame(index=False)
    frame["neighborhood"] = None
    forecast = regular.forecast(frame)
    require(forecast.index.equals(frame.index))
    forecast.index = pd.MultiIndex.from_arrays([frame.opened_at, frame.service, [""] * len(frame)])
    require(forecast.index.is_unique)
    grouped = {at: rows.droplevel(0) for at, rows in forecast.groupby(level=0, sort=False)}

    class Batch(Predictor):
        def table_at(self, step):
            return grouped[step]

    fast = Batch(bundle)
    shares = {display.share_words(k / 10)[0]: k for k in range(11)}

    def one(model, name, step):
        prediction = model.predict(name, None, step, for_display=True)
        return token(filing.resident_projection(model, prediction, step, policy), shares)

    codes = {name: ["x"] * len(steps) for name in reader.SERVICES}
    for i, at in enumerate(steps):
        for name in names:
            value = one(fast, name, at)
            if i in (0, len(steps) // 2, len(steps) - 1):
                require(value == one(regular, name, at))
            codes[name][i] = value
    raw = canonical(dict(schema=1, source_utc=cutoff.strftime(reader.CLOCK), start_utc=now.strftime(reader.CLOCK),
                         end_utc=end.strftime(reader.CLOCK), services=codes))
    grid = reader._verified_grid(raw, digest(raw), now)
    require(grid.end == end and grid.start == now and grid.source == cutoff)
    return raw


def generated_grid():
    with TemporaryDirectory(prefix="synthetic-batch-") as tmp:
        return render_fixture(build_fixture(Path(tmp)))


def validate_window(raw, now, expected):
    grid = reader._verified_grid(raw, expected, now)
    require(grid.source == NOW - timedelta(minutes=30) and grid.start == NOW)
    require(grid.end == NOW + WINDOW * reader.STEP)
    require(all(x == "x" for x in grid.rows[reader.SERVICES.index(reader.HELD)]))
    for i in (0, WINDOW // 2, WINDOW - 1):
        require(any(values[i] != "x" for values in grid.rows))
    return grid


def publish(store, raw, expected, now=NOW):
    """Commit the evidence only after durable, byte-for-byte readback.

    Each name has a single immutable generation. An identical retry is safe.
    A conflict, ambiguous write or missing publication can never renew freshness.
    """
    grid = validate_window(raw, now, expected)
    record = canonical({"scope": SCOPE, "source": grid.source.strftime(reader.CLOCK),
                        "grid_sha256": expected, "slots": len(grid.rows[0])})
    if store.get("published.json") is not None:
        return readback(store, expected, now)
    for key, value in (("grid.json", raw), ("published.json", record)):
        existing = store.get(key)
        if existing is None:
            try:
                store.create(key, value)
            except (FileExistsError, TimeoutError):
                # A competing publisher or a lost acknowledgment must prove the exact bytes.
                pass
        require(store.get(key) == value)
    return readback(store, expected, now)


def readback(store, expected, now):
    marker = store.get("published.json")
    grid = validate_window(store.get("grid.json"), now, expected)
    require(marker == canonical({"scope": SCOPE, "source": grid.source.strftime(reader.CLOCK),
                                 "grid_sha256": expected, "slots": len(grid.rows[0])}))
    return grid


class Memory:
    def __init__(self, fault="never"):
        require(fault in STATES)
        self.fault = fault
        self.values = {}

    def get(self, name):
        return self.values.get(name)

    def create(self, name, value):
        if name in self.values:
            raise FileExistsError
        if self.fault == "before" or (self.fault == "marker" and name == "published.json"):
            raise TimeoutError
        self.values[name] = value
        if self.fault == "after":
            raise TimeoutError


def rehearse(raw, expected):
    """Outbound access is unnecessary. All bad cases use an isolated store."""
    clean = Memory("after")
    answer = publish(clean, raw, expected)
    require(publish(clean, raw, expected) == answer and len(clean.values) == 2)
    require(readback(clean, expected, answer.end - timedelta(microseconds=1)) == answer)
    paused = Memory("marker")
    try:
        publish(paused, raw, expected)
    except ValueError:
        require(paused.values == {"grid.json": raw})
    else:
        raise Rejected("Incomplete publication appeared committed")
    try:
        readback(paused, expected, NOW)
    except ValueError:
        pass
    else:
        raise Rejected("Partial grid visible")
    paused.fault = "never"
    require(publish(paused, raw, expected) == answer and paused.values == clean.values)
    broken = Memory()
    broken.values.update(clean.values)
    broken.values["grid.json"] += b" "
    for call in (lambda: readback(clean, expected, answer.end), lambda: readback(broken, expected, NOW),
                 lambda: publish(Memory("before"), raw, expected), lambda: publish(broken, raw, expected)):
        try:
            call()
        except ValueError:
            continue
        raise Rejected("Failure was not contained")
    return answer


if __name__ == "__main__":
    require(len(sys.argv) == 1)
    data = generated_grid()
    checked = rehearse(data, EXPECTED)
    print(f"Invented batch checked. Categories {len(checked.rows)}, slots {len(checked.rows[0])}.")
    print(f"Generated grid SHA-256 {digest(data)}")
