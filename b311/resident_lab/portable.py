"""Authenticated, bounded input format for the fictional-scenario trial.

The serving process receives a pinned ciphertext, a pinned verification key
and a separately mounted 32-byte decryption key. No training corpus, Windows
account material or serialized Python objects are needed in the runtime.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from b311.features import feature_names
from b311.models import TIME_SLOTS

from .ensemble import check
from .language import EXCLUDE, clean
from .domain import HELD_SERVICES
from .predict import HistoricalModel, Structural


PURPOSE = b"boston311/ir3/generated-trial/v1"
LIMIT = 20 * 1024 * 1024
MAX_EXPANDED = 24 * 1024 * 1024
METHODS = {"intake": "adaptive", "remaining": "incumbent"}
# Size and dtype checks are for this reviewed release family. Unsupported
# service state may contain NaN, which is a missing value in LightGBM.
REFERENCE = {
    "slot": ("f8", (105, 3, 3)), "state": ("f8", (105, 50)),
    "allowed": ("?", (105,)), "gbm": ("u1", None), "meta": ("u1", None),
}
DECISION = {
    "part": ("f8", (105, 4, 6, 3)), "pressure": ("f4", (105, 11)),
    "wait_table": ("f8", (105, 2, 20)), "wait_weekday_table": ("f8", (105, 7, 2, 20)),
    "wait_all_table": ("f8", (2, 20)), "wait_final_eligible": ("?", (105, 33)),
    "wait_ratios": ("f8", (2,)), "wait_final_pressure": ("f4", (105, 11)),
    "wait_counts": ("i8", (105, 32)), "intake_weights": ("f8", (5,)),
    "intake_center": ("f4", (768,)), "intake_enabled": ("?", (1,)), "info": ("u1", None),
}
for _name, _cols in (("clock", 47), ("presence", 48), ("bert", 816)):
    DECISION["intake_" + _name + "_map"] = ("i4", (105,))
    DECISION["intake_" + _name + "_beta"] = ("f4", (75, _cols, 3))


def _header(name, shape, dtype, schema):
    kind, expected = schema[name]
    check(dtype == np.dtype(kind) and not dtype.hasobject)
    check(type(shape) is tuple and all(type(n) is int and n > 0 for n in shape))
    if expected is None:
        check(len(shape) == 1 and shape[0] <= (12_000_000 if name == "gbm" else 65536))
    else:
        check(shape == expected)


def _shape(values, schema):
    check(set(values) == set(schema))
    for name, data in values.items():
        check(type(data) is np.ndarray)
        _header(name, data.shape, data.dtype, schema)
        if name == "state":
            check(not np.isinf(data).any())
        else:
            check(np.isfinite(data).all())


def _dict(pairs):
    result = {}
    for k, v in pairs:
        check(k not in result)
        result[k] = v
    return result


def _bad_constant(_):
    raise ValueError("Nonfinite metadata")


def metadata(value):
    item = json.loads(value.tobytes(), object_pairs_hook=_dict, parse_constant=_bad_constant)
    check(type(item) is dict)
    return item


def validate_parameters(ref, policy):
    _shape(ref, REFERENCE)
    _shape(policy, DECISION)
    origin, info = metadata(ref["meta"]), metadata(policy["info"])
    check(set(origin) == {"calendar_cutoff", "categories", "features", "history", "max_bin_seen",
                          "numerical", "plan", "roster", "scope", "slot_order"})
    check(set(info) == {"study", "method", "purpose", "cutoff", "locked", "score",
                        "text_support", "interpolation_guard"})
    check(origin["history"] == "pre-reserve" and origin["calendar_cutoff"] == "2026-11-22 08:30:00")
    check(origin["scope"] == "independent local historical research")
    check(info["study"] == "IR3" and info["purpose"] == "local-research")
    check(info["cutoff"] == "2026-11-22 08:30" and info["method"] == METHODS)
    check(info["interpolation_guard"] is True and info["text_support"] is True)
    check(all(re.fullmatch("[a-f0-9]{64}", key) for key in (origin["plan"], info["score"], info["locked"])))
    check(origin["features"] == feature_names() + ["from_legacy_system"])
    check(origin["numerical"] == origin["features"][2:])
    check(set(origin["categories"]) == {"service", "neighborhood"} and origin["slot_order"] == list(TIME_SLOTS))
    for names in origin["categories"].values():
        check(type(names) is list and all(type(s) is str and 0 < len(s) <= 180 for s in names))
        check(len(names) == len(set(names)))
    roster = origin["roster"]
    check(type(roster) is dict and len(roster) == int(ref["allowed"].sum()) and len(roster) >= 11)
    check(all(type(i) is int and 0 <= i < len(ref["allowed"]) and ref["allowed"][i] for i in roster.values()))
    check(len(set(roster.values())) == len(roster) and "Illegal Graffiti" not in roster)
    check([roster[name] for name in sorted(roster)] == sorted(roster.values()))
    check(all(name in HELD_SERVICES or not EXCLUDE.search(name) for name in roster))
    check(not policy["wait_final_eligible"][~ref["allowed"]].any())
    for table in (ref["slot"], policy["part"]):
        check((table >= 0).all() and (table <= 1).all() and (np.diff(table, axis=-1) >= -1e-10).all())
    for name in ("wait_table", "wait_weekday_table", "wait_all_table"):
        curve = policy[name]
        check((curve >= -1e-10).all() and (curve.sum(axis=-2) <= 1 + 1e-9).all())
        check((np.diff(curve, axis=-1) >= -1e-9).all())
    check((policy["wait_counts"] >= 0).all() and (policy["wait_ratios"] > 0).all())
    check(bool(policy["intake_enabled"][0]) and policy["intake_weights"][-1] > 1.e-8)
    weights = policy["intake_weights"]
    check((weights >= 0).all() and abs(weights.sum() - 1.) < 1.e-9)
    for family in ("clock", "presence", "bert"):
        codes = policy["intake_" + family + "_map"]
        check(int(codes.min()) >= 0 and int(codes.max()) + 2 == len(policy["intake_" + family + "_beta"]))
    return origin, info


def parameter_digest(ref, policy):
    """Compare every coefficient and ordered mapping with the trusted source."""
    validate_parameters(ref, policy)
    digest = hashlib.sha256(PURPOSE)
    for group, data in (("reference", ref), ("decision", policy)):
        for name in sorted(data):
            array = data[name]
            label = json.dumps([group, name, array.dtype.str, array.shape], separators=(",", ":")).encode()
            digest.update(len(label).to_bytes(4, "big"))
            digest.update(label)
            digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _preflight(entry, fp):
    prefix, key = entry.filename[:-4].split("_", 1)
    schema = REFERENCE if prefix == "reference" else DECISION
    # Never allocate from the shape of an unchecked .npy header.
    check(np.lib.format.read_magic(fp) == (1, 0))
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(fp, max_header_size=2048)
    _header(key, shape, dtype, schema)
    check(fp.tell() + int(np.prod(shape)) * dtype.itemsize == entry.file_size)


def _unpack(raw: bytes):
    names = {"reference_" + k + ".npy" for k in REFERENCE} | {"decision_" + k + ".npy" for k in DECISION}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        check(len(entries) == len(names) and set(archive.namelist()) == names)
        check(all(0 < z.file_size <= 12_100_000 and z.compress_type == zipfile.ZIP_DEFLATED for z in entries))
        check(sum(z.file_size for z in entries) <= MAX_EXPANDED)
        for entry in entries:
            with archive.open(entry) as fp:
                _preflight(entry, fp)
    with np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=2048) as bundle:
        reference = {k: bundle["reference_" + k] for k in REFERENCE}
        decision = {k: bundle["decision_" + k] for k in DECISION}
    validate_parameters(reference, decision)
    return reference, decision


def authenticated(blob: bytes, pin: str, public_key: bytes, key: bytes) -> bytes:
    """Use standard Ed25519 verification and AES-GCM. Verify before parsing."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    check(type(blob) is bytes and 92 < len(blob) <= LIMIT)
    check(type(key) is bytes and len(key) == 32 and type(public_key) is bytes and len(public_key) == 32)
    check(hashlib.sha256(blob).hexdigest() == pin)
    signature, nonce, ciphertext = blob[:64], blob[64:76], blob[76:]
    Ed25519PublicKey.from_public_bytes(public_key).verify(signature, PURPOSE + nonce + ciphertext)
    return AESGCM(key).decrypt(nonce, ciphertext, PURPOSE)


def load_bytes(blob, pin, public_key, key, encode):
    try:
        ref, policy = _unpack(authenticated(blob, pin, public_key, key))
        return HistoricalModel(Structural(ref), policy, encode, clean)
    except Exception:
        raise ValueError("The protected trial package could not be verified.") from None


def from_mounts(model_path: Path, secret_path: Path, pin: str, verification_hex: str, encode):
    """Paths are operator-controlled. No client input participates in resolution."""
    try:
        check(re.fullmatch("[a-f0-9]{64}", pin) and re.fullmatch("[a-f0-9]{64}", verification_hex))
        check(model_path.is_file() and model_path.resolve() == model_path and not model_path.is_symlink())
        with model_path.open("rb") as handle:
            encrypted = handle.read(LIMIT + 1)
        # A version-pinned platform secret can be a projected mount.
        with secret_path.open("rb") as handle:
            key = handle.read(33)
        return load_bytes(encrypted, pin, bytes.fromhex(verification_hex), key, encode)
    except Exception:
        raise ValueError("Unable to initialize the private model.") from None
