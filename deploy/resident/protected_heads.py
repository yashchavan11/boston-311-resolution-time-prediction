"""Authenticate the optional numerical model for the existing private worker.

Only a separately signed release can select this format. Plaintext is
restricted to the model builder and the worker's memory.
"""
from __future__ import annotations

import hashlib
import io
import os
import zipfile

from .protocol import RESIDENT_SCHEMA, SERVICES, accept


MAX_SEALED = 4_000_000
PURPOSE = b"boston-311/resident/minilm/v2/" + RESIDENT_SCHEMA.encode("ascii")


def key_for(secret):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    accept(type(secret) is bytes and len(secret) == 32)
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=PURPOSE).derive(secret)


def encrypt(arrays, roster, secret):
    """Build in memory with a new nonce and an independently scoped key."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    import numpy as np
    from b311.resident_lab.mini_forecast import validate

    validate(arrays, roster)
    content = io.BytesIO()
    np.savez(content, **arrays)
    accept(content.tell() < MAX_SEALED - 28)
    nonce = os.urandom(12)
    return nonce + AESGCM(key_for(secret)).encrypt(nonce, content.getvalue(), PURPOSE)


def decrypt(ciphertext, roster, secret):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    import numpy as np
    from b311.resident_lab.mini_forecast import expected_keys, validate

    accept(type(ciphertext) is bytes and 28 < len(ciphertext) <= MAX_SEALED)
    raw = AESGCM(key_for(secret)).decrypt(ciphertext[:12], ciphertext[12:], PURPOSE)
    stream = io.BytesIO(raw)
    expected = {name + ".npy" for name in expected_keys()}
    with zipfile.ZipFile(stream) as archive:
        files = archive.infolist()
        accept(len(files) == len(expected) and {entry.filename for entry in files} == expected)
        accept(all(entry.compress_type == zipfile.ZIP_STORED and 0 < entry.file_size < MAX_SEALED
                   for entry in files))
        accept(sum(entry.file_size for entry in files) < MAX_SEALED)
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as model:
        arrays = {key: model[key] for key in model.files}
    validate(arrays, roster)
    return arrays


def parts(approval):
    """The original signature remains valid only on its original weekly contract."""
    accept(type(approval) is bytes)
    if len(approval) == 64:
        return approval, None, None
    index = 64 + len(SERVICES)
    accept(index + 28 < len(approval) <= index + MAX_SEALED)
    return approval[:64], approval[64:index], approval[index:]


def digest(ciphertext):
    accept(type(ciphertext) is bytes and 28 < len(ciphertext) <= MAX_SEALED)
    return hashlib.sha256(ciphertext).hexdigest()
