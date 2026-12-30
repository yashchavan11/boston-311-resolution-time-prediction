"""Generated parameter banks and timing checks. No fitted artifact is distributed."""
from datetime import datetime, timedelta, timezone
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from b311.resident_lab import mini, mini_forecast as mf
from b311.resident_lab.domain import Observation
from deploy.resident import protocol, protected_heads, worker


def generated():
    population = np.array([False, True, True])
    params = {"allowed": population, "first_day": np.array([False, True, False])}
    for name, width in mf.FEATURES.items():
        params[name + "_center"] = np.zeros(mini.WIDTH, dtype=np.float32)
        weights = np.array([.5, 0., 0., .5] if name == "remaining" else [.5, 0., 0., 0., .5])
        params[name + "_weights"] = weights
        for code, n in zip(mf.EXPERTS, (width, width + 1, width + 1 + mini.WIDTH)):
            key = name + "_" + code
            params[key + "_map"] = np.arange(3, dtype=np.int32)
            params[key + "_beta"] = np.zeros((4, n, 3), np.float32)
    return params


def sample(age, words="", state="open"):
    start = datetime(2027, 4, 2, 12, 0, tzinfo=timezone.utc)
    return Observation("Pothole", start, start + timedelta(seconds=age), state, words)


def reference():
    return SimpleNamespace(
        lock=Lock(), ref=SimpleNamespace(roster={"Pothole": 1, "Street Light Outage": 2},
                                        forecast=Mock(return_value=np.array([[.2, .31, .7]]))),
        workload=np.zeros((3, 11)), daypart=np.broadcast_to([.3, .5, .6], (3, 4, 6, 3)),
        history={"final_pressure": np.zeros((3, 11))},
    )


def make():
    ref = reference()
    encoder = Mock(return_value=np.zeros((1, mini.WIDTH), np.float16))
    return mf.MiniForecast(ref, generated(), encoder, ref.ref.roster)


def test_complete_parameter_shapes_and_cipher_roundtrip():
    arrays = generated()
    assert mf.validate(arrays, [1, 2])
    key = bytes(range(32))
    ciphertext = protected_heads.encrypt(arrays, [1, 2], key)
    result = protected_heads.decrypt(ciphertext, [1, 2], key)
    assert set(result) == set(arrays) == mf.expected_keys()
    for k, a in arrays.items():
        np.testing.assert_array_equal(a, result[k])
    rules = bytes([4] * len(protocol.SERVICES))
    approval = bytes(64) + rules + ciphertext
    assert protected_heads.parts(approval) == (bytes(64), rules, ciphertext)
    assert protected_heads.parts(bytes(64)) == (bytes(64), None, None)
    with pytest.raises(protocol.Invalid):
        protected_heads.parts(bytes(64) + rules)


@pytest.mark.parametrize("bad", ["extra", "not_numeric", "invalid_size", "roster", "negative", "infinite",
                                  "different_coding", "invalid_activation", "disabled_encoder", "too_many_groups"])
def test_parameter_bank_must_match_the_approved_shape(bad):
    a = generated()
    if bad == "extra":
        a["observations"] = np.arange(30)
    elif bad == "not_numeric":
        a["intake_center"] = np.array(["invented"])
    elif bad == "invalid_size":
        a["remaining_mini_beta"] = np.zeros((4, 11, 3), np.float32)
    elif bad == "roster":
        a["allowed"][1] = False
    elif bad == "negative":
        a["intake_weights"][0] = -1.
    elif bad == "infinite":
        a["intake_center"][0] = np.inf
    elif bad == "different_coding":
        a["remaining_mini_map"][1:] = [2, 1]
    elif bad == "invalid_activation":
        a["first_day"][0] = True
    elif bad == "disabled_encoder":
        a["remaining_weights"][:] = [1., 0., 0., 0.]
    else:
        a["intake_mini_map"][2] = 10000
    with pytest.raises(ValueError):
        mf.validate(a, [1, 2])


@pytest.mark.parametrize("age", [0, 3, 120, 299, 300, 3599])
def test_immediate_structural_fallback_and_real_earlier_support(age):
    model = make()
    p = model.predict(sample(age), age)
    assert p == dict(probabilities=(.2, .31, .7), used_text=False, used_area=False, first_day=True)
    assert model.predict(sample(age), age, use_words=True) == p
    model.encoder.assert_not_called()
    blank = model.predict(sample(age, "hole"), age, use_words=True, area="Dorchester")
    np.testing.assert_allclose(blank["probabilities"], [.25, .405, .65])
    assert blank["used_area"] and blank["used_text"]
    assert model.reference.ref.forecast.call_args.kwargs["neighborhood"] == "Dorchester"
    model.encoder.assert_called_once_with(["hole"])


def test_late_text_uses_the_correct_prior_and_cannot_shorten_or_use_an_area():
    model = make()
    control = np.array([.1, .2, .35])
    with patch.object(mf, "historical_gate", return_value=("ready", control, .55)) as gate:
        for age in (3600, 86400, 2592000):
            answer = model.predict(sample(age, "broken street light"), age, use_words=True)
            assert answer["used_text"] is True and not answer["used_area"] and not answer["first_day"]
            np.testing.assert_allclose(answer["probabilities"], control)
            assert gate.call_args.args[2] == age / 3600
            with pytest.raises(ValueError):
                model.predict(sample(age), age, area="Dorchester")
        model.reference.ref.forecast.assert_not_called()


def test_status_and_support_rejections_precede_text_encoding():
    model = make()
    assert model.predict(sample(900, "hole", "closed"), 900, use_words=True) is None
    with patch.object(mf, "historical_gate", return_value=("support", None, .25)):
        assert model.predict(sample(7200, "hole"), 7200, use_words=True) is None
    with pytest.raises(ValueError):
        model.predict(sample(800, "hole"), 800)
    with pytest.raises(ValueError):
        model.predict(sample(7200), 7199)
    model.encoder.assert_not_called()


def test_encoder_pin_and_word_projection():
    encoder = object.__new__(mini.MiniEncoder)
    encoder.tokenizer = Mock()
    for word in ("", "123", "blocked@example", "test/record", "road " * 800):
        with pytest.raises(ValueError):
            encoder.ids(word)
    encoder.tokenizer.encode.assert_not_called()
    assert len(mini.FILES) == 6 and len(mini.REVISION) == 40
    assert set(worker.WORDS) and all(0 < len(x) < 100 for x in worker.WORDS)
