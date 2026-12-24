"""Tests for the model that is released: trees trained on both systems, averaged with counted curves.

The counting models have their own tests. These cover what only the
chosen recipe has: a trained part that learns from legacy and new-system
cases, is stored as text in a bundle, is carried from one daily bundle to
the next, and must never learn from anything recorded after its cutoff.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from b311.bundle import BundleError, load_bundle
from b311.recipes import LEGACY_FLAG, RECIPES, FittedModel, check_curves, load_model
from b311.release import build_bundle
from b311.serving.app import create_app
from b311.serving.predictor import Predictor
from b311.target import cumulative_incidence  # noqa: F401  (imported to fail early if the target module changes shape)
from b311.training import fit_recipe, new_system_training_data
from tests.test_adapters import new_row
from tests.test_target_and_features import stamp
from tests.worlds import two_system_world

T = pd.Timestamp
BLEND = "blend_slot_curve_joint_gbm"
CUTOFF = T("2026-12-10 08:30")
ROUNDS = 25


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return two_system_world(tmp_path_factory.mktemp("two-systems"))


@pytest.fixture(scope="module")
def fitted(world):
    return fit_recipe(BLEND, world, CUTOFF, n_rounds=ROUNDS)


@pytest.fixture(scope="module")
def probe(world):
    """Requests to forecast: the inputs of the last 60 new-system cases known at the cutoff."""
    return new_system_training_data(world, CUTOFF).features.tail(60).reset_index(drop=True)


@pytest.fixture(scope="module")
def bundle_dir(world, fitted, tmp_path_factory):
    folder = tmp_path_factory.mktemp("tree-bundle") / "current"
    model, info = fitted
    build_bundle(world, folder, model_version="blend-test", trained=model, as_of_time=CUTOFF,
                 provenance={"trained_as_of": info["trained_as_of"], "training": info}, evaluation={"summary": "test"})
    return folder


class TestFitting:
    def test_it_learns_from_both_systems_and_says_how_much_of_each(self, fitted):
        model, info = fitted
        assert info["recipe"] == BLEND and info["trained_as_of"] == str(CUTOFF)
        assert info["new_system_cases"] > 1000 and info["legacy_cases"] > 3000
        assert model.counting is not None and model.trees is not None
        assert LEGACY_FLAG in model.trees.feature_columns, "the trees are told which system a row came from"

    def test_forecasts_are_valid_curves(self, fitted, probe):
        cif = fitted[0].predict_cif(probe)
        check_curves(cif)
        assert cif.shape[0] == len(probe)

    def test_the_forecast_is_the_plain_average_of_the_two_parts(self, fitted, probe):
        model, _ = fitted
        counting = FittedModel(RECIPES["curve_daily_time_slot"], model.counting, None).predict_cif(probe)
        trees = FittedModel(RECIPES["gbm_joint_flag"], None, model.trees).predict_cif(probe)
        assert np.allclose(model.predict_cif(probe), (counting + trees) / 2.0, atol=1e-12)
        assert np.abs(counting - trees).max() > 1e-3, "the two parts are different models, so the average is not a formality"

    def test_legacy_preparation_works_when_no_request_type_is_flagged_as_unreliable(self, world):
        # The synthetic legacy stream never breaks, so nothing is flagged. An earlier version crashed here:
        # a column of missing values is not a column of dates.
        from b311.asof import as_of
        from b311.pooled import prepare_legacy, unreliable_from
        legacy = as_of(world[world["source_system"] == "legacy"], CUTOFF)
        assert unreliable_from(legacy) == {}
        history = prepare_legacy(world, as_of(world[world["source_system"] == "new_system"], CUTOFF).reset_index(drop=True), CUTOFF)
        assert len(history.cases) > 3000 and history.trusted_until.notna().all()


class TestNothingAfterTheCutoffIsLearned:
    def test_rewriting_everything_after_the_cutoff_leaves_the_model_unchanged(self, world, fitted, probe, tmp_path):
        """The brief's test, for the trained model: change later events and outcomes, and a forecast must not move."""
        altered = world.copy()
        late = altered["closed_at"].isna() | (altered["closed_at"] >= CUTOFF)
        # Every case that was open at the cutoff now closes one minute after it.
        altered.loc[late, "is_closed"] = True
        altered.loc[late, "closed_at"] = CUTOFF + pd.Timedelta(minutes=1)
        altered.loc[late, "closed_at_utc"] = altered.loc[late, "closed_at"].dt.tz_localize("America/New_York").dt.tz_convert("UTC")
        altered.loc[late, "closure_class"] = "resolved"
        # And a burst of new cases arrives after the cutoff.
        extra = two_system_world(tmp_path, extra_new_rows=[
            new_row(f"BCS-0095{i:04d}", stamp(CUTOFF + pd.Timedelta(hours=1, minutes=i)), stamp(CUTOFF + pd.Timedelta(hours=2, minutes=i))) for i in range(300)])
        burst = extra[extra["opened_at"] >= CUTOFF + pd.Timedelta(hours=1)]
        altered = pd.concat([altered, burst[burst["case_id"].astype(str).str.startswith("BCS-0095")]], ignore_index=True)

        again, info = fit_recipe(BLEND, altered, CUTOFF, n_rounds=ROUNDS)
        assert info["new_system_cases"] == fitted[1]["new_system_cases"] and info["legacy_cases"] == fitted[1]["legacy_cases"]
        assert np.array_equal(again.predict_cif(probe), fitted[0].predict_cif(probe)), "what happened after the cutoff reached the model"

    def test_an_earlier_cutoff_gives_a_different_model(self, world, fitted, probe):
        earlier, info = fit_recipe(BLEND, world, CUTOFF - pd.Timedelta(days=30), n_rounds=ROUNDS)
        assert info["new_system_cases"] < fitted[1]["new_system_cases"]
        assert not np.array_equal(earlier.predict_cif(probe), fitted[0].predict_cif(probe)), "the cutoff must decide what is learned"


class TestBundlesWithTrees:
    def test_the_bundle_holds_the_trees_as_text_and_hashes_them(self, bundle_dir):
        names = sorted(p.name for p in bundle_dir.iterdir())
        assert names == ["curves.json", "evaluation.json", "evidence.json", "manifest.json", "model.txt", "options.json", "state.json"]
        manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
        assert "model.txt" in manifest["files"] and manifest["recipe"] == BLEND
        assert (bundle_dir / "model.txt").read_text(encoding="utf-8").startswith("tree"), "LightGBM's text format, not a pickled object"

    def test_saving_and_loading_does_not_change_a_forecast(self, bundle_dir, fitted, probe):
        bundle = load_bundle(bundle_dir)
        again = load_model(bundle.recipe, bundle.curves, bundle.trees_text, bundle.manifest.get("trees"))
        assert np.allclose(again.predict_cif(probe), fitted[0].predict_cif(probe), atol=1e-12)

    def test_the_service_answers_from_it(self, bundle_dir):
        client = TestClient(create_app(bundle_dir, admin_token="t", rate_limit_per_minute=1000, now=lambda: CUTOFF + pd.Timedelta(hours=5)))
        answer = client.get("/api/v1/predictions", params={"service": "Pothole", "neighborhood": "Dorchester"})
        assert answer.status_code == 200 and answer.json()["status"] == "supported"
        chances = [point["probability"] for point in answer.json()["estimate"]["closed_within"]]
        assert len(chances) == 5 and all(0.0 <= c <= 1.0 for c in chances) and chances == sorted(chances)
        facts = client.get("/api/v1/model").json()
        assert facts["recipe"] == BLEND and facts["provenance"]["trained_as_of"] == str(CUTOFF)
        assert "training" not in facts["provenance"]
        assert load_bundle(bundle_dir).manifest["provenance"]["training"]["legacy_cases"] > 3000

    def test_one_request_and_a_table_of_requests_get_the_same_answer(self, bundle_dir):
        predictor = Predictor(load_bundle(bundle_dir))
        at = CUTOFF + pd.Timedelta(hours=5)
        single = predictor.predict("Pothole", "Dorchester", at)
        table = predictor.forecast(pd.DataFrame({"service": ["Pothole"], "neighborhood": ["Dorchester"], "opened_at": [at]}))
        assert single["estimate"]["closed_within"][2]["probability"] == pytest.approx(float(table["closed_within_7d"].iloc[0]), abs=5e-4)

    def test_a_recipe_with_trees_cannot_be_built_without_them(self, world, tmp_path):
        with pytest.raises(ValueError):
            build_bundle(world, tmp_path / "b", model_version="x", recipe=BLEND, as_of_time=CUTOFF)

    def test_a_bundle_whose_trees_were_altered_is_refused(self, bundle_dir, tmp_path):
        copy = tmp_path / "copy"
        shutil.copytree(bundle_dir, copy)
        text = (copy / "model.txt").read_text(encoding="utf-8")
        (copy / "model.txt").write_text(text.replace("leaf_value=", "leaf_value=9", 1), encoding="utf-8")
        with pytest.raises(BundleError):
            load_bundle(copy)


class TestTheDailyRefresh:
    def test_a_daily_rebuild_carries_the_trees_unchanged_and_recounts_the_curves(self, world, bundle_dir, tmp_path):
        first = load_bundle(bundle_dir)
        later = CUTOFF + pd.Timedelta(days=5)
        build_bundle(world, tmp_path / "next", model_version="blend-test", carry_from=first, as_of_time=later)
        second = load_bundle(tmp_path / "next")
        assert second.recipe == first.recipe and second.trees_text == first.trees_text, "the trained part changes only when a new model is promoted"
        assert second.manifest["trees"] == first.manifest["trees"]
        assert second.curves != first.curves, "five more days of cases were counted"
        assert second.data_cutoff == later and second.manifest["provenance"]["trained_as_of"] == str(CUTOFF), "two dates: counted to, and trained as of"

    def test_a_daily_rebuild_cannot_switch_recipe(self, world, bundle_dir, tmp_path):
        with pytest.raises(ValueError):
            build_bundle(world, tmp_path / "next", model_version="x", recipe="service_curve_daily", carry_from=load_bundle(bundle_dir), as_of_time=CUTOFF)
