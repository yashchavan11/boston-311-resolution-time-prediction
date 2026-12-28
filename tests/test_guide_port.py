"""Generated-only contract tests for the guide's private Linux runtime."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import numpy as np
import pytest

from b311.features import feature_names
from b311.models import TIME_SLOTS
from b311.resident_lab import domain, encoder, examples, language, portable
from deploy.guide.package import seal


def metadata(obj):
    return np.frombuffer(json.dumps(obj, sort_keys=True).encode(), dtype=np.uint8)


def arrays(schema):
    return {name: np.zeros(shape or (1,), dtype=dtype) for name, (dtype, shape) in schema.items()}


def fixture():
    ref, decision = arrays(portable.REFERENCE), arrays(portable.DECISION)
    names = [f"Test category {k:03}" for k in range(15)]
    columns = feature_names() + ["from_legacy_system"]
    ref["allowed"][:15] = True
    ref["meta"] = metadata({"calendar_cutoff": "2026-11-22 08:30:00",
                            "categories": {"service": names, "neighborhood": ["unknown"]},
                            "features": columns, "history": "pre-reserve", "max_bin_seen": 4,
                            "numerical": columns[2:], "plan": "a" * 64, "roster": dict(zip(names, range(15))),
                            "scope": "independent local historical research", "slot_order": list(TIME_SLOTS)})
    decision["info"] = metadata({"study": "IR3", "method": portable.METHODS, "purpose": "local-research",
                                 "cutoff": "2026-11-22 08:30", "locked": "b" * 64, "score": "c" * 64,
                                 "text_support": True, "interpolation_guard": True})
    decision["wait_ratios"][:] = 1.
    decision["intake_enabled"][0] = True
    decision["intake_weights"][:] = .2
    for branch in ("clock", "presence", "bert"):
        decision[f"intake_{branch}_map"][:74] = np.arange(74)
    manifest = {"edition": "IR3-private", "verified": True, "plan": "a" * 64,
                "locked": "b" * 64, "score": "c" * 64, "methods": portable.METHODS}
    return ref, decision, manifest


def test_parameters_survive_authenticated_transport_in_memory():
    ref, decision, manifest = fixture()
    signer = Ed25519PrivateKey.generate()
    key = AESGCM.generate_key(bit_length=256)
    digest = portable.parameter_digest(ref, decision)
    release = seal(ref, decision, manifest, key, signer, approved_parameters=digest)
    blob = release.encrypted
    got = portable._unpack(portable.authenticated(blob, release.digest, release.verification_key, key))
    for target, source in zip(got, (ref, decision)):
        assert source.keys() == target.keys()
        for name in source:
            np.testing.assert_array_equal(source[name], target[name])
    tampered = blob[:-1] + bytes([blob[-1] ^ 1])
    for record, pin, public, decryption in (
        (blob, "0" * 64, release.verification_key, key),
        (tampered, hashlib.sha256(tampered).hexdigest(), release.verification_key, key),
        (blob, release.digest, b"q" * 32, key),
        (blob, release.digest, release.verification_key, b"k" * 32),
    ):
        with patch.object(portable, "_unpack", side_effect=AssertionError) as decoder:
            with pytest.raises(ValueError, match="protected trial package"):
                portable.load_bytes(record, pin, public, decryption, None)
            decoder.assert_not_called()


def test_pin_rejects_same_shape_parameter_change_and_unreviewed_metadata():
    ref, policy, info = fixture()
    pin = portable.parameter_digest(ref, policy)
    old = portable.metadata(ref["meta"])
    sk = Ed25519PrivateKey.generate()
    key = AESGCM.generate_key(bit_length=256)

    def attempt():
        with pytest.raises(ValueError):
            seal(ref, policy, info, key, sk, approved_parameters=pin)

    policy["intake_bert_beta"][0, 0, 0] = .5
    attempt()
    policy["intake_bert_beta"][0, 0, 0] = 0.
    altered = old["roster"].copy()
    first, second = list(altered)[:2]
    altered[first], altered[second] = altered[second], altered[first]
    for change in ({"roster": altered}, {"slot_order": old["slot_order"][::-1]},
                   {"scope": {"extra": True}}, {"features": old["features"][::-1]},
                   {"categories": {**old["categories"], "neighborhood": ["replaced"]}}):
        ref["meta"] = metadata({**old, **change})
        attempt()
    ref["meta"] = metadata(old)
    info["verified"] = False
    attempt()


def test_wrong_shape_and_incongruent_size_fail_before_array_allocation():
    for shape in ((100000000, 3), (105, 3, 3)):
        buffer = io.BytesIO()
        np.lib.format.write_array_header_1_0(buffer, {
            "descr": "<f8", "fortran_order": False, "shape": shape,
        })
        entry = SimpleNamespace(filename="reference_slot.npy", file_size=buffer.tell() + 8)
        buffer.seek(0)
        with pytest.raises(ValueError):
            portable._preflight(entry, buffer)
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr("another", "unapproved")
    with pytest.raises(ValueError):
        portable._unpack(raw.getvalue())


def test_missing_operator_file_is_sanitized(tmp_path):
    with pytest.raises(ValueError) as err:
        portable.from_mounts(tmp_path / "private-operator-path", tmp_path / "unknown", "0"*64, "1"*64, None)
    assert str(err.value) == "Unable to initialize the private model."
    assert err.value.__suppress_context__


def test_source_files_are_untrusted_until_checked(tmp_path):
    with pytest.raises(ValueError):
        encoder.verify_assets(tmp_path)
    for key in encoder.FILES:
        (tmp_path / key).write_bytes(b"bad")
    with pytest.raises(ValueError):
        encoder.verify_assets(tmp_path)


def test_bounded_cleaning_and_invalid_labels():
    clean = language.clean("Pothole PHOTO by the curb. Case closed on Tuesday.")
    assert "pothole" in clean and not any(v in clean for v in ("photo", "closed", "tuesday"))
    assert not language.clean("social security number")
    assert not any(c.isdigit() for c in language.clean("12 broken lights by 4 buildings"))
    for invalid in ("", "unknown-example", "road/extra", ["street"], None):
        with pytest.raises(domain.Refused):
            examples.example(None, invalid)


def test_private_trial_modules_do_not_import_case_transport():
    import ast
    folder = Path(encoder.__file__).parent
    for file in ("domain", "examples", "language", "encoder", "portable", "answers", "predict"):
        tree = ast.parse((folder / (file + ".py")).read_text(encoding="utf8"))
        denied = {"sources", "service", "installed", "http_site", "requests", "http.client", "urllib", "socket"}
        for statement in ast.walk(tree):
            if isinstance(statement, ast.Import):
                assert all(t.name not in denied for t in statement.names)
            if isinstance(statement, ast.ImportFrom):
                assert (statement.module or "").split(".")[-1] not in denied
