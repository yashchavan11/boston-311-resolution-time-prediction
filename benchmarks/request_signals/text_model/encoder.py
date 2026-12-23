"""The local text encoder: loaded from disk, run on the CPU, and never allowed to reach the network.

This module runs in the separate text environment (see README.md), not in the project's own.
It turns sentences into vectors of 384 numbers with sentence-transformers/all-MiniLM-L6-v2.

Three things are enforced here and not left to the caller:

offline       the libraries are told to stay offline before they are imported, and ``no_network`` makes
              any attempt to open a connection an error. Loading and encoding are done inside it.
checked       the files on disk are compared with the checksums in model_manifest.json before the model
              is loaded. A file that differs by one byte stops the load.
no stored     nothing is written. The vectors go back to the caller in memory.
vectors

What may be encoded is not decided here: this function cannot know where a sentence came from.
It is decided where sentences are loaded. While work on what residents wrote is paused, the only
loader that exists in this package is ``synthetic.py``, and the sample's own loader refuses to
return text (``field_audit.load_sample``).
"""
from __future__ import annotations

import contextlib
import os
import socket
from pathlib import Path
from typing import List, Sequence

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "outputs" / "request_signals" / "models" / "all-MiniLM-L6-v2"
DIMENSIONS = 384
OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
           "DO_NOT_TRACK": "1"}


class NetworkUsed(RuntimeError):
    """Something tried to open a network connection while the encoder was meant to be offline."""


def stay_offline() -> None:
    """Tell the libraries to make no network call. Must run before they are imported."""
    os.environ.update(OFFLINE)


@contextlib.contextmanager
def no_network():
    """Inside this block, opening any connection raises ``NetworkUsed``."""
    def refuse(*args, **kwargs):
        raise NetworkUsed("a network connection was attempted while the text encoder was running offline")

    original = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)
    socket.socket.connect = refuse; socket.socket.connect_ex = refuse; socket.create_connection = refuse; socket.getaddrinfo = refuse
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo = original


def load(folder: Path = MODEL_DIR, threads: int | None = None):
    """Load the model from disk after checking its files. Returns a SentenceTransformer on the CPU."""
    stay_offline()
    from benchmarks.request_signals.text_model import fetch_model

    problems = fetch_model.verify(Path(folder))
    if problems:
        raise RuntimeError("the model files do not match model_manifest.json: " + "; ".join(problems))
    import torch
    from sentence_transformers import SentenceTransformer

    if threads:
        torch.set_num_threads(int(threads))
    return SentenceTransformer(str(folder), device="cpu", local_files_only=True)


def encode(model, texts: Sequence[str], batch_size: int = 32):
    """Vectors of length 1 for the given sentences, as a float32 array of shape (sentences, 384)."""
    import numpy as np

    texts = [str(t) for t in texts]
    if not texts:
        return np.zeros((0, DIMENSIONS), dtype="float32")
    vectors = model.encode(list(texts), batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype="float32")
