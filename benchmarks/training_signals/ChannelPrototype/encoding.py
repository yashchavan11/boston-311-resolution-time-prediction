"""Feature extraction. This module has no access to outcomes or the hidden law."""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from generator import check
from hazards import structured
import settings_channels as spec


@dataclass(frozen=True)
class Blocks:
    context: sparse.csr_matrix
    flags: sparse.csr_matrix
    text: sparse.csr_matrix
    pixels: sparse.csr_matrix
    style: sparse.csr_matrix

    def design(self, arm):
        check(arm in spec.ARMS, "Unknown design")
        parts = [self.context]
        if arm != "structured":
            parts.append(self.flags)
        if arm in ("text", "combined", "style"):
            parts.append(self.text)
        if arm in ("pixels", "combined", "style"):
            parts.append(self.pixels)
        if arm == "style":
            parts.append(self.style)
        result = sparse.hstack(parts, format="csr", dtype=np.float32)
        check(np.isfinite(result.data).all(), "Nonfinite representation")
        return result


def describe(array, available):
    """Standardized intensity and orientation summaries of visible arrays."""
    check(array.ndim == 3 and min(array.shape[1:]) >= 8 and array.dtype == np.uint8
          and available.shape == (len(array),) and available.dtype == bool, "Invalid sensor shape")
    features = np.zeros((len(array), 23), dtype=np.float32)
    style = np.zeros((len(array), 2), dtype=np.float32)
    selected = np.flatnonzero(available)
    for start in range(0, len(selected), 256):
        idx = selected[start:start+256]
        raw = array[idx].astype(np.float64)
        axes = (1,2)
        mean, deviation = raw.mean(axis=axes), raw.std(axis=axes)
        style[idx] = np.column_stack((mean,deviation))
        z = (raw - mean[:,None,None]) / np.maximum(deviation, 1e-6)[:,None,None]
        percentiles = np.percentile(z, (1,5,10,25,50,75,90,95,99), axis=axes).T
        dy, dx = np.gradient(z,axis=axes)
        mag = np.hypot(dx,dy)
        bins = np.floor(8 * (np.arctan2(dy,dx) % np.pi) / np.pi).astype(int) % 8
        hist = np.stack([np.sum(mag*(bins == k), axis=axes) for k in range(8)],axis=1)
        hist /= np.maximum(hist.sum(axis=1,keepdims=True), 1e-12)
        extra = np.column_stack(((z**3).mean(axis=axes), (z**4).mean(axis=axes),
                                 mag.mean(axis=axes), mag.std(axis=axes),
                                 (z[:,1:,:]*z[:,:-1,:]).mean(axis=axes),
                                 (z[:,:,1:]*z[:,:,:-1]).mean(axis=axes)))
        features[idx] = np.column_stack((percentiles, hist, extra))
    check(np.isfinite(features).all() and np.isfinite(style).all(), "Invalid sensor representation")
    return features, style


def train_words(train, material):
    """A fitted vocabulary uses only visible messages in the mature fit."""
    texts = [material.words[i] for i in train if material.text[i]]
    if not texts:
        return None
    return TfidfVectorizer(dtype=np.float32, **spec.VOCAB).fit(texts)


def row_blocks(indices, context, material, visual, vectorizer):
    t, image = material.text[indices], material.image[indices]
    texts = [material.words[i] if material.text[i] else "" for i in indices]
    if vectorizer is None:
        matrix = sparse.csr_matrix((len(indices),0),dtype=np.float32)
    else:
        matrix = vectorizer.transform(texts).tocsr()
    cap = np.asarray([sum(ch.isupper() for ch in s)/max(1,len(s)) for s in texts])
    marks = np.asarray([s.count("!") for s in texts])
    size, raw = visual
    flags = np.column_stack((t,image,t & image))
    style = np.column_stack((cap, marks, raw[indices]))
    return Blocks(sparse.csr_matrix(structured(context.cell[indices])), sparse.csr_matrix(flags),
                  matrix, sparse.csr_matrix(size[indices]), sparse.csr_matrix(style))
