"""Owner-only model loading. No serialized Python objects, credentials or ticket history."""

from __future__ import annotations

import ctypes
from ctypes import wintypes as wt
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

from .ensemble import check
from .predict import HistoricalModel, Structural


class _Blob(ctypes.Structure):
    _fields_ = [("size", wt.DWORD), ("pointer", ctypes.POINTER(ctypes.c_ubyte))]


def _blob(raw):
    return _Blob(len(raw), (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw))


def _protected(raw, plan):
    """Open an authenticated model from the current Windows account only."""
    check(os.name == "nt" and len(raw) < 100_000_000 and len(plan) == 64)
    api = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    unlock = api.CryptUnprotectData
    pointer = ctypes.POINTER(_Blob)
    unlock.argtypes = [pointer, ctypes.POINTER(wt.LPWSTR), pointer, wt.LPVOID, wt.LPVOID, wt.DWORD, pointer]
    unlock.restype = wt.BOOL
    kernel.LocalFree.argtypes = [wt.HLOCAL]
    kernel.LocalFree.restype = wt.HLOCAL
    payload = _blob(raw)
    context = _blob(("Boston311-IR3|research_model|" + plan).encode("ascii"))
    opened = _Blob()
    check(unlock(ctypes.byref(payload), None, ctypes.byref(context), None, None, 1, ctypes.byref(opened)))
    try:
        content = io.BytesIO(ctypes.string_at(opened.pointer, opened.size))
        with np.load(content, allow_pickle=False) as bundle:
            values = {key: bundle[key] for key in bundle.files}
        check(all(v.dtype.kind in "fibu" and not v.dtype.hasobject for v in values.values()))
        return values
    finally:
        ctypes.memset(opened.pointer, 0, opened.size)
        kernel.LocalFree(ctypes.cast(opened.pointer, wt.HLOCAL))


def _read(root: Path, name: str, expected: str) -> bytes:
    item = root / name
    check(item.is_file() and item.resolve() == item and not item.is_symlink())
    check(item.stat().st_size < 100_000_000 and item.stat().st_nlink == 1)
    content = item.read_bytes()
    check(hashlib.sha256(content).hexdigest() == expected)
    return content


def load(root: Path, installation_sha: str, encode, clean):
    """Load a checked private installation, never a path from an HTTP request."""
    check(sys.flags.isolated and sys.dont_write_bytecode and __debug__)
    check(root.resolve() == root and not root.is_symlink())
    info = json.loads(_read(root, "installation.json", installation_sha))
    check(info["edition"] == "IR3-private" and info["verified"] is True)
    values = {}
    for name in ("reference", "decision"):
        encrypted = _read(root, name + ".dpapi", info[name])
        values[name] = _protected(encrypted, info["plan"])
    ref = Structural(values["reference"])
    model = HistoricalModel(ref, values["decision"], encode, clean)
    check(ref.meta["plan"] == info["plan"])
    check(model.meta["score"] == info["score"] and model.meta["locked"] == info["locked"])
    check(model.meta["method"] == info["methods"])
    check(model.meta["interpolation_guard"] and model.meta["text_support"])
    return model
