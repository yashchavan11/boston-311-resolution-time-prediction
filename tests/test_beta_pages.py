"""No GitHub, external services or City files. The signed-archive gate has separate tests."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pandas as pd
import pytest

from b311.bundle import load_bundle
from b311.ops import beta_pages as beta
from b311.release import build_bundle
from b311.serving import filing, predictor
from b311.training import fit_recipe
from tests.resident_world import resident_rows
from tests.worlds import two_system_world

CUT = pd.Timestamp("2026-10-21 15:00")
NOW = datetime(2026, 10, 21, 19, 26, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(predictor, "FLOOR_FILE", Path(predictor.__file__).parents[1] / "release_floor.json")
        work = tmp_path_factory.mktemp("filing-projection")
        invented = resident_rows(CUT, established_graffiti=True, demo_catalog=True)
        world = two_system_world(work / "generated", new_start="2026-06-03 10:00:00",
                                 new_days=140, extra_new_rows=invented)
        model, _ = fit_recipe(beta.RECIPE, world, CUT, n_rounds=4)
        folder = work / "signed-shape"
        rules = {"released_recipe": beta.RECIPE, "forecasts_released": True, "longest_horizon_days": 30,
                 "limited_services": {beta.HOLD: "held"}, "horizon_notes": {"30": "pending"}}
        build_bundle(world, folder, model_version="generated-for-test", trained=model, as_of_time=CUT, policy=rules,
                     created_at_utc="2026-10-21T19:15:00Z", provenance={"snapshot_id": "invented"},
                     evaluation={"summary": "must stay private"})
        yield load_bundle(folder)


@pytest.fixture(scope="module")
def grid(model):
    return beta.render(model, NOW)


def test_full_grid_reproduces_the_actual_serving_rule_and_expiry(model, grid):
    live = predictor.Predictor(model)
    policy = filing.load_display_checks()
    start, end = beta.validate(grid)
    assert start == pd.Timestamp(NOW).floor("5min")
    assert end - beta.utc(grid["source_utc"]) == beta.MAX_AGE - beta.STEP
    assert set(grid["services"][beta.HOLD]) == {"x"}
    assert set(grid["services"]["Other"]) == {"x"}
    assert len(grid["services"]) == 23 and len(beta.canonical(grid)) < 128 * 1024
    distinct = {code for series in grid["services"].values() for code in series}
    assert "x" in distinct and distinct & beta.RATES and distinct & beta.TOKENS
    for i in (1, 87, 175, 277, 403):
        clock = (start + i * beta.STEP).tz_convert(beta.BOSTON).tz_localize(None)
        for name, values in grid["services"].items():
            if values[i] == "x":
                continue
            raw = live.predict(name, None, clock, for_display=True)
            answer = filing.resident_projection(live, raw, clock, policy)["answer"]
            assert beta.headline(values[i]) == answer["headline"]


def test_semantic_and_clock_parity_with_the_browser(grid):
    if not shutil.which("node"):
        pytest.skip("Needs Node")
    script = """
    const p = require('./beta.js'), data = JSON.parse(require('fs').readFileSync(0, 'utf8'));
    const start = Date.parse(data.grid.start_utc), end = Date.parse(data.grid.end_utc);
    if (!p.validate(data.grid) || !p.parse(JSON.stringify(data.grid))) process.exit(1);
    for (const [token, text] of Object.entries(data.phrases)) if (p.words(token) !== text) process.exit(2);
    for (const [name, row] of Object.entries(data.grid.services)) {
      for (const [clock, expected] of [[start - 1, "x"], [start, row[0]], [end - 1, row.at(-1)], [end, "x"]]) {
        if (p.decision(data.grid, name, clock) !== expected) process.exit(3);
      }
    }
    """
    job = {"grid": grid, "phrases": {key: beta.headline(key) for key in beta.RATES | beta.TOKENS}}
    done = subprocess.run([shutil.which("node"), "-e", script], text=True, input=json.dumps(job),
                          cwd=beta.STATIC, capture_output=True, timeout=30)
    assert done.returncode == 0


@pytest.mark.parametrize("bad", ["extra", "missing", "held", "unlisted", "invalid", "broad", "wrong", "raw",
                                 "earlier", "later", "shift", "clock", "flag", "empty", "partial"])
def test_untrusted_display_outputs_are_refused(grid, bad):
    sample = json.loads(beta.canonical(grid))
    services = sample["services"]
    if bad == "extra":
        sample["private"] = "value"
    if bad == "missing":
        del services["Pothole"]
    if bad == "held":
        services[beta.HOLD][0] = "f7-3"
    if bad == "unlisted":
        services["New Category"] = services["Pothole"]
    if bad == "invalid":
        services["Pothole"][0] = "f7-11"
    if bad == "broad":
        services["Pothole"][0] = "h3"
    if bad == "wrong":
        services["Needle Pickup"][0] = "w3"
    if bad == "raw":
        services["Pothole"][0] = .321
    if bad == "earlier":
        sample["source_utc"] = "2026-10-11T18:00:00Z"
    if bad == "later":
        sample["source_utc"] = sample["end_utc"]
    if bad == "shift":
        sample["start_utc"] = "2026-10-21T20:04:00Z"
    if bad == "clock":
        sample["start_utc"] = "2026-10-21T20:05:00"
    if bad == "flag":
        sample["schema"] = True
    if bad == "empty":
        services["Street Light Outage"] = []
    if bad == "partial":
        services["Pothole"].pop()
    with pytest.raises(ValueError):
        beta.canonical(sample)


def test_publication_layout_and_every_extra_or_edited_file(tmp_path, grid):
    folder = tmp_path / "review"
    digest = beta.write_new(folder, grid, now=NOW)
    assert len(digest) == 64 and beta.verify_site(folder, NOW) == digest
    paired, site = beta.verify_site(folder, NOW, full=True)
    assert paired == digest and len(site) == 64 and site != digest
    assert {item.name for item in folder.iterdir()} == beta.FILES
    assert b"must stay private" not in (folder / "decisions.json").read_bytes()
    with pytest.raises(ValueError):
        beta.write_new(folder, grid, now=NOW)
    for when in (NOW - timedelta(hours=1), NOW + timedelta(hours=36)):
        with pytest.raises(ValueError):
            beta.verify_site(folder, when)
    for name in beta.FILES:
        f = folder / name
        original = f.read_bytes()
        f.write_bytes(original + b"\n")
        with pytest.raises(ValueError):
            beta.verify_site(folder, NOW)
        f.write_bytes(original)
    (folder / "unapproved").touch()
    with pytest.raises(ValueError):
        beta.verify_site(folder, NOW)


def test_repeat_hour_is_silenced_and_spring_clock_does_not_invent_a_slot():
    def moments(day):
        start = pd.Timestamp(day, tz="UTC")
        return list(beta._moments(start, start + pd.Timedelta(hours=12)))
    fall, spring = [moments(day) for day in ("2026-11-01", "2026-03-08")]
    assert len(fall) == len(spring) == 144 and fall.count(None) == 24
    assert all(moment is None or moment.hour != 1 for moment in fall)
    assert all(moment is not None and moment.hour != 2 for moment in spring)


@pytest.mark.parametrize("closed,support,month,result", [
    (11, 100, 30, True), (10, 100, 30, False), (90, 100, 30, False),
    (89, 100, 30, True), (30, 99, 30, False), (25, 100, 29, False),
])
def test_additional_publication_thresholds(closed, support, month, result):
    item = {"status": "supported", "horizons": [1, 3, 7],
            "recent_cases_old_enough": {**dict.fromkeys(("1", "3", "7"), support), "30": month},
            "recent_cases_closed": dict.fromkeys(("1", "3", "7"), closed)}
    assert beta.eligible(item) is result
    item["held_back_by_policy"] = True
    assert beta.eligible(item) is False


def test_resident_publication_cannot_be_started_with_local_or_extra_arguments(capsys):
    assert beta.main([]) == beta.main(["publish", "--real"]) == 2
    assert beta.main(["build"]) == 1
    assert "refused" in capsys.readouterr().out.lower()


def test_private_snapshot_evidence_limits_future_delivery_and_cannot_add_private_fields():
    from tests.test_source_evidence import fixture_manifest
    bundle = SimpleNamespace(data_cutoff=CUT, manifest=fixture_manifest(), manifest_sha256="c" * 64)
    cutoff, start, end = beta._clock(bundle, NOW)
    assert end < cutoff + beta.MAX_AGE and cutoff <= start < end
    bundle.manifest["provenance"]["daily_source"]["extra"] = "unapproved"
    with pytest.raises(ValueError):
        beta._clock(bundle, NOW)


@pytest.mark.parametrize("prior", [True, False])
def test_offline_approval_cannot_skip_a_later_private_change(monkeypatch, tmp_path, model, prior):
    from b311.ops import approved_recount, hosted
    from b311.serving import fetch

    state = {"phase": "loaded"}
    (tmp_path / "release_approval.json").write_text('{"announcement_sha256":"' + "d" * 64 + '"}')
    env = dict.fromkeys(("B311_STATE_READ_TOKEN", "B311_BUNDLE_KEY", "B311_OPS_STORE", "B311_SNAPSHOT_STORE",
                         "B311_STATE_REPO", "B311_STATE_RELEASE", "B311_LOADED_STATE", "GITHUB_RUN_ID",
                         "GITHUB_RUN_ATTEMPT"), "generated")
    monkeypatch.setattr(beta, "context", lambda _: (tmp_path, tmp_path, "check" if prior else "recount"))
    monkeypatch.setattr(beta, "render", lambda *_: {})
    monkeypatch.setattr(hosted, "state_store", lambda *_: object())
    monkeypatch.setattr(approved_recount, "verified_predecessor", lambda **_: model)
    monkeypatch.setattr(approved_recount, "recount", lambda **_: model)
    monkeypatch.setattr(fetch, "private_release_reader", lambda *args, **kwargs: lambda *_: b"observer")

    def moved(config, remote, expected=None):
        if expected is state:
            raise ValueError("changed predecessor")
        return state, []

    monkeypatch.setattr(hosted, "_check_predecessor", moved)
    with pytest.raises(ValueError, match="changed predecessor"):
        beta.build(env)
    assert not (tmp_path / "resident-output").exists()
    monkeypatch.setattr(hosted, "_check_predecessor", lambda *args, **kwargs: (state, []))
    with pytest.raises(beta.Refused):
        beta.build(env)
    assert not (tmp_path / "resident-output").exists()


def test_cutoff_must_be_elapsed_and_unambiguous_and_current():
    for stamp in (pd.Timestamp("2026-11-01 01:30"), pd.Timestamp("2026-03-08 02:30"), CUT):
        with pytest.raises(Exception):
            beta._clock(SimpleNamespace(data_cutoff=stamp, manifest={"provenance": {}}), NOW - timedelta(days=2))
