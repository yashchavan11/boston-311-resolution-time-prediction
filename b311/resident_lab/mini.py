"""Single-request CPU inference for the pinned all-MiniLM-L6-v2 text encoder.

Only the reviewed vocabulary projection reaches this component. It consumes
no URLs or records. The numerical path matches the local research settings
of 160 WordPieces, last-layer mean pooling and unit-length normalization.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

import numpy as np

from .array_bert import activation, layer_norm
from .ensemble import check


REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
WIDTH = 384
LAYERS = 6
HEADS = 12
DIM = WIDTH // HEADS
LIMIT = 160


def verify_assets(folder: Path) -> None:
    check(folder.is_dir() and folder.resolve() == folder and not folder.is_symlink())
    check({p.name for p in folder.iterdir()} == FILES.keys())
    for name, digest in FILES.items():
        path = folder / name
        check(path.is_file() and path.resolve() == path and not path.is_symlink() and path.stat().st_nlink == 1)
        with path.open("rb") as source:
            check(hashlib.file_digest(source, "sha256").hexdigest() == digest)


class MiniEncoder:
    """Run the complete encoder without padding for one selected word sequence."""

    def __init__(self, folder: Path):
        verify_assets(folder)
        from safetensors import safe_open
        from scipy.special import erf
        from tokenizers import Tokenizer

        self.erf = erf
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=LIMIT)
        check(self.tokenizer.token_to_id("[CLS]") == 101 and self.tokenizer.token_to_id("[SEP]") == 102)
        self.params = {}
        with safe_open(str(folder / "model.safetensors"), framework="numpy", device="cpu") as source:
            for key in source.keys():
                if key == "embeddings.position_ids" or key.startswith("pooler."):
                    continue
                tensor = source.get_tensor(key)
                check(tensor.dtype == np.float32)
                tensor.setflags(write=False)
                self.params[key] = tensor
        check(len(self.params) == 5 + LAYERS * 16)
        check(self.params["embeddings.word_embeddings.weight"].shape == (30522, WIDTH))
        check(self.params["embeddings.position_embeddings.weight"].shape == (512, WIDTH))

    def ids(self, text: str) -> list[int]:
        check(type(text) is str and 0 < len(text) <= 1500 and re.fullmatch("[a-z]+(?:'[a-z]+)?(?: [a-z]+(?:'[a-z]+)?)*", text))
        encoded = self.tokenizer.encode(text, add_special_tokens=True)
        result = encoded.ids
        check(2 <= len(result) <= LIMIT and result[0] == 101 and result[-1] == 102)
        check(all(type(t) is int and 0 <= t < 30522 for t in result))
        check(encoded.attention_mask == [1] * len(result) and encoded.type_ids == [0] * len(result))
        return result

    def __call__(self, items: list[str]) -> np.ndarray:
        check(type(items) is list and len(items) == 1)
        return self.encode_ids(self.ids(items[0])).astype("<f2")

    def encode_ids(self, ids: list[int]) -> np.ndarray:
        n = len(ids)
        check(2 <= n <= LIMIT and ids[0] == 101 and ids[-1] == 102)
        check(all(type(t) is int and 0 <= t < 30522 for t in ids))
        p = self.params

        def norm(x, name):
            return layer_norm(x, p[name + ".weight"], p[name + ".bias"])

        def dense(x, name):
            return x @ p[name + ".weight"].T + p[name + ".bias"]

        x = (p["embeddings.word_embeddings.weight"][ids]
             + p["embeddings.token_type_embeddings.weight"][0]
             + p["embeddings.position_embeddings.weight"][:n])
        x = norm(x, "embeddings.LayerNorm")
        for i in range(LAYERS):
            prefix = f"encoder.layer.{i}."
            q, k, v = (
                dense(x, prefix + "attention.self." + name).reshape(n, HEADS, DIM).transpose(1, 0, 2)
                for name in ("query", "key", "value")
            )
            scores = (q @ k.transpose(0, 2, 1)) / np.float32(np.sqrt(DIM))
            scores -= scores.max(axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights /= weights.sum(axis=-1, keepdims=True)
            values = (weights @ v).transpose(1, 0, 2).reshape(n, WIDTH)
            attention = dense(values, prefix + "attention.output.dense")
            residual = norm(attention + x, prefix + "attention.output.LayerNorm")
            hidden = activation(dense(residual, prefix + "intermediate.dense"), self.erf)
            x = norm(dense(hidden, prefix + "output.dense") + residual, prefix + "output.LayerNorm")
            check(x.dtype == np.float32)
        # CLS and SEP carry the same weight as the other unpadded tokens.
        mean = x.mean(axis=0, keepdims=True)
        length = np.linalg.norm(mean)
        check(np.isfinite(length) and length > 0.)
        result = mean / length
        check(result.shape == (1, WIDTH) and np.isfinite(result).all())
        return result
