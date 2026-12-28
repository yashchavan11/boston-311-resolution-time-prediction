"""CPU-only evaluation of one pinned BERT encoder, all 12 layers in float32.

This is a research implementation for the signed guide. It is deliberately
restricted to single, unpaired, cleaned inputs from the existing pipeline.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from b311.resident_lab.encoder import verify_assets
from b311.resident_lab.ensemble import check


def layer_norm(values, gain, offset):
    delta = values - values.mean(axis=-1, keepdims=True)
    variance = np.mean(delta * delta, axis=-1, keepdims=True)
    return delta / np.sqrt(variance + np.float32(1.e-12)) * gain + offset


def activation(values, erf):
    """Exact Gaussian error linear unit without the optional tanh approximation."""
    return np.float32(.5) * values * (np.float32(1.) + erf(values / np.sqrt(np.float32(2.))))


class Encoder:
    def __init__(self, folder: Path):
        verify_assets(folder)
        from safetensors import safe_open
        from tokenizers import Tokenizer
        from scipy.special import erf

        self.erf = erf
        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        check(tokenizer.token_to_id("[CLS]") == 101 and tokenizer.token_to_id("[SEP]") == 102)
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=160)
        self.tokenizer = tokenizer
        self.params = {}
        with safe_open(str(folder / "model.safetensors"), framework="numpy", device="cpu") as src:
            for name in src.keys():
                if name.startswith(("bert.embeddings.", "bert.encoder.layer.")):
                    tensor = src.get_tensor(name)
                    check(tensor.dtype == np.float32)
                    tensor.setflags(write=False)
                    self.params[name[5:]] = tensor
        check(len(self.params) == 5 + 12 * 16)
        check(self.params["embeddings.word_embeddings.weight"].shape == (30522, 768))
        check(self.params["embeddings.position_embeddings.weight"].shape == (512, 768))

    def ids(self, text):
        check(type(text) is str and 0 < len(text) <= 1500 and not re.search(r"[\d@:/\\]", text))
        encoded = self.tokenizer.encode(text, add_special_tokens=True)
        ids = encoded.ids
        check(2 <= len(ids) <= 160 and ids[0] == 101 and ids[-1] == 102)
        check(all(type(t) is int and 0 <= t < 30522 for t in ids))
        check(encoded.type_ids == [0] * len(ids) and encoded.attention_mask == [1] * len(ids))
        return ids

    def __call__(self, items: list[str]) -> np.ndarray:
        check(type(items) is list and len(items) == 1)
        ids = self.ids(items[0])
        n = len(ids)
        p = self.params

        def norm(x, key):
            return layer_norm(x, p[key + ".gamma"], p[key + ".beta"])

        def dense(x, key):
            return x @ p[key + ".weight"].T + p[key + ".bias"]

        # Padding keys have zero attention weight at every depth. No real
        # query or pooled output depends on a padding query. Retain CLS/SEP.
        h = (p["embeddings.word_embeddings.weight"][ids] +
             p["embeddings.token_type_embeddings.weight"][0] +
             p["embeddings.position_embeddings.weight"][:n])
        h = norm(h, "embeddings.LayerNorm")
        total = np.zeros_like(h)
        for i in range(12):
            prefix = f"encoder.layer.{i}."
            q, k, v = (dense(h, prefix + "attention.self." + part).reshape(n, 12, 64).transpose(1, 0, 2)
                       for part in ("query", "key", "value"))
            score = (q @ k.transpose(0, 2, 1)) / np.float32(8.)
            score -= score.max(axis=-1, keepdims=True)
            weights = np.exp(score)
            weights /= weights.sum(axis=-1, keepdims=True)
            heads = (weights @ v).transpose(1, 0, 2).reshape(n, 768)
            attention = dense(heads, prefix + "attention.output.dense")
            residual = norm(attention + h, prefix + "attention.output.LayerNorm")
            x = dense(residual, prefix + "intermediate.dense")
            gelu = activation(x, self.erf)
            h = norm(dense(gelu, prefix + "output.dense") + residual, prefix + "output.LayerNorm")
            check(h.dtype == np.float32)
            if i >= 8:
                total += h * np.float32(.25)
        pooled = total.mean(axis=0, keepdims=True)
        vector = (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype("<f2")
        check(vector.shape == (1, 768) and np.allclose(np.linalg.norm(vector.astype(float), axis=1), 1, atol=.003))
        return vector
