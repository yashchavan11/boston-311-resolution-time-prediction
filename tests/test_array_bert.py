"""Deterministic tests for a single, fixed pretrained encoder's inference path."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from b311.resident_lab import array_bert, encoder, trial
from deploy.guide import image


def test_exact_population_normalization_and_beta():
    x = np.array([[1., 3., 5.], [-1., -1., -1.]], dtype=np.float32)
    gain = np.array([2., 1., 3.], dtype=np.float32)
    bias = np.array([.5, -.25, 1.], dtype=np.float32)
    out = array_bert.layer_norm(x, gain, bias)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out[0], [-2 * np.sqrt(1.5)+.5, -.25, 3 * np.sqrt(1.5)+1], atol=1.e-6)
    np.testing.assert_array_equal(out[1], bias)


def test_token_contract_rejects_bad_boundaries_segments_and_contact_markers():
    worker = object.__new__(array_bert.Encoder)
    worker.tokenizer = Mock()
    value = worker.tokenizer.encode
    for s in (None, "", "p" * 1501, "x/y", "x:y", "x@y", "test1", "test\\x"):
        with pytest.raises(ValueError):
            worker.ids(s)
    value.assert_not_called()
    for ids, segments, mask in (([101, 102], [0, 1], [1, 1]), ([101, 102], [0, 0], [1, 0]),
                                ([1, 102], [0, 0], [1, 1]), ([101, 2], [0, 0], [1, 1]),
                                ([101, 102], [], []), ([101, -1, 102], [0, 0, 0], [1, 1, 1]),
                                ([101, 30522, 102], [0, 0, 0], [1, 1, 1]),
                                ([101] * 160 + [102], [0] * 161, [1] * 161)):
        value.return_value = SimpleNamespace(ids=ids, type_ids=segments, attention_mask=mask)
        with pytest.raises(ValueError):
            worker.ids("tree")
    value.return_value = SimpleNamespace(ids=[101, 102], type_ids=[0, 0], attention_mask=[1, 1])
    assert worker.ids("tree") == [101, 102]
    with pytest.raises(ValueError):
        worker(["tree", "tree"])


def test_encoder_refuses_modified_assets_before_import(tmp_path):
    for name in encoder.FILES:
        (tmp_path / name).write_bytes(b"invented")
    with pytest.raises(ValueError):
        array_bert.Encoder(tmp_path)
    assert "b311/resident_lab/array_bert.py" in image.SOURCE
    assert "torch" not in image.ARRAY_LIBRARIES and "transformers" not in image.ARRAY_LIBRARIES
    assert {"numpy", "lightgbm", "tokenizers", "safetensors", "scipy"} <= image.ARRAY_LIBRARIES


def test_engine_requires_an_exact_operator_choice(monkeypatch):
    monkeypatch.delenv("GUIDE_ENCODER", raising=False)
    assert trial.engine() is encoder.Encoder
    monkeypatch.setenv("GUIDE_ENCODER", "array-fp32")
    assert trial.engine() is array_bert.Encoder
    for mode in ("", "unreviewed", "fp16", "online", "ARRAY-FP32"):
        monkeypatch.setenv("GUIDE_ENCODER", mode)
        with pytest.raises(ValueError):
            trial.engine()


def test_array_image_rejects_an_out_of_place_member_and_absent_license(tmp_path):
    import io

    package = ("native/libgomp.so.1", "native/LICENSE", "tokenizers/__init__.py", "lightgbm/__init__.py",
               "safetensors/__init__.py", "scipy/__init__.py", "numpy/__init__.py", "pandas/__init__.py",
               "uvicorn/__init__.py")
    for i, paths in enumerate((package + ("torch/__init__.py",), package + ("transformers/__init__.py",),
                               tuple(path for path in package if path != "native/LICENSE"),
                               tuple(path for path in package if path != "native/libgomp.so.1"))):
        file = tmp_path / f"lib-{i}.tar.gz"
        diff, _ = image.layer([("opt/guide/python/" + p, io.BytesIO(b"x"), 1) for p in paths], file)
        with pytest.raises(ValueError):
            image.assemble_array(tmp_path, tmp_path / "unused", [(file, diff, None), None, None, None])
        assert not (tmp_path / "unused").exists()


def test_readiness_signal_is_separate_from_example_responses(capsys):
    import json

    trial.measurement("array_ready")
    trial.measurement("reference_ready")
    events = [json.loads(row) for row in capsys.readouterr().out.splitlines()]
    assert events == [{"event": "array_ready", "elapsed_ms": 0}, {"event": "reference_ready", "elapsed_ms": 0}]
    with pytest.raises(ValueError):
        trial.measurement("other")


def test_exact_gelu_on_small_invented_tensor():
    # A slice of the BERT feed-forward block. Exercise exact GELU and
    # population layer normalization independently of the pretrained files.
    from scipy.special import erf
    import math

    x = np.array([-.34, .23, .1, -1., 3.1, .03, 1.e-6], np.float32)
    reference = np.array([.5 * float(t) * (1. + math.erf(float(t) / math.sqrt(2.))) for t in x])
    calculated = array_bert.activation(x, erf)
    assert calculated.dtype == np.float32
    np.testing.assert_allclose(calculated, reference, atol=2.e-7)


def test_all_layers_against_a_per_head_reference():
    """Nonuniform toy weights with full widths, explicit heads and all three real tokens."""
    from scipy.special import erf, ndtr, softmax

    rng = np.random.default_rng(941)

    def draw(shape, scale=.1):
        return rng.normal(0, scale, shape).astype(np.float32)

    def standard(x, dims):
        y = x.astype(np.float64)
        return ((y - y.mean(axis=1, keepdims=True)) / np.sqrt(y.var(axis=1, keepdims=True) + 1.e-12)
                * dims[0] + dims[1]).astype(np.float32)

    model = object.__new__(array_bert.Encoder)
    model.erf = erf
    model.ids = lambda text: [101, 9, 102]
    p = model.params = {}
    p["embeddings.word_embeddings.weight"] = draw((103, 768))
    p["embeddings.token_type_embeddings.weight"] = draw((1, 768))
    p["embeddings.position_embeddings.weight"] = draw((3, 768))
    gain, offset = 1 + draw(768), draw(768)
    p["embeddings.LayerNorm.gamma"], p["embeddings.LayerNorm.beta"] = gain, offset
    hidden = standard(p["embeddings.word_embeddings.weight"][[101, 9, 102]]
                      + p["embeddings.token_type_embeddings.weight"]
                      + p["embeddings.position_embeddings.weight"], (gain, offset))
    # Share large matrices to keep the test small. Layer biases and gains vary.
    qkv = [draw((768, 768), .021) for _ in range(3)]
    project = draw((768, 768), .009)
    inner, outer = draw((3072, 768), .018), draw((768, 3072), .006)
    history = []
    for i in range(12):
        pre = "encoder.layer." + str(i) + "."

        def project_row(x, w, key):
            b = draw(w.shape[0], .03)
            p[pre+key+".weight"], p[pre+key+".bias"] = w, b
            return x.dot(w.T) + b

        def normalize(x, key):
            dims = (1 + draw(768), draw(768))
            p[pre+key+".gamma"], p[pre+key+".beta"] = dims
            return standard(x, dims)

        q, k, v = [project_row(hidden, weights, "attention.self." + name)
                   for name, weights in zip(("query", "key", "value"), qkv)]
        heads = []
        for block in np.array_split(np.arange(768), 12):
            logits = q[:, block].dot(k[:, block].T) / np.sqrt(64.)
            heads.append(softmax(logits, axis=1).dot(v[:, block]))
        combined = project_row(np.concatenate(heads, axis=1).astype(np.float32), project, "attention.output.dense")
        z = normalize(combined + hidden, "attention.output.LayerNorm")
        middle = project_row(z, inner, "intermediate.dense")
        out = project_row(middle * ndtr(middle), outer, "output.dense")
        hidden = normalize(z + out, "output.LayerNorm")
        history.append(hidden)
    mean = np.mean(np.stack(history[-4:]), axis=(0, 1))
    expected = mean / np.linalg.norm(mean)
    actual = model(["tree"])
    assert actual.dtype == np.float16 and actual.shape == (1, 768)
    np.testing.assert_allclose(actual[0].astype(float), expected, atol=8.e-5, rtol=0.)
