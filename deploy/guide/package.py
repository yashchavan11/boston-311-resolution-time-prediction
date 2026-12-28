"""Offline packaging of a verified guide. This module is excluded from cloud builds.

No shell arguments, logging or output files. The caller authenticates the
Windows installation, owns signing keys and controls any transfer approval.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import os

import numpy as np

from b311.resident_lab.ensemble import check
from b311.resident_lab.portable import LIMIT, PURPOSE, METHODS, parameter_digest, validate_parameters


@dataclass(frozen=True, repr=False)
class Release:
    encrypted: bytes
    digest: str
    verification_key: bytes


def seal(reference, policy, installation, encryption_key: bytes, signer, *, approved_parameters: str) -> Release:
    """Require independent approval of the source before calling this function."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    check(type(encryption_key) is bytes and len(encryption_key) == 32)
    check(isinstance(signer, Ed25519PrivateKey))
    check(parameter_digest(reference, policy) == approved_parameters)
    origin, info = validate_parameters(reference, policy)
    check(installation["edition"] == "IR3-private" and installation["verified"] is True)
    check(installation["plan"] == origin["plan"] and installation["locked"] == info["locked"])
    check(installation["score"] == info["score"] and installation["methods"] == METHODS)
    arrays = {"reference_" + k: v for k, v in reference.items()}
    arrays.update({"decision_" + k: v for k, v in policy.items()})
    nonce = os.urandom(12)
    with io.BytesIO() as content:
        np.savez_compressed(content, **arrays)
        encrypted = AESGCM(encryption_key).encrypt(nonce, content.getvalue(), PURPOSE)
    signature = signer.sign(PURPOSE + nonce + encrypted)
    blob = signature + nonce + encrypted
    check(92 < len(blob) <= LIMIT)
    return Release(blob, hashlib.sha256(blob).hexdigest(), signer.public_key().public_bytes_raw())
