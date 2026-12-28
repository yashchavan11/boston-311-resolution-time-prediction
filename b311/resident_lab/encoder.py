"""Pinned offline BERT inference. The entire model runs on the service CPU."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re

import numpy as np

from .ensemble import check


FILES = {'config.json': '7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20',
         'model.safetensors': '68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3',
         'tokenizer.json': 'ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98',
         'tokenizer_config.json': 'a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10',
         'vocab.txt': '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'}


def verify_assets(folder: Path) -> None:
    check(folder.is_dir() and folder.resolve() == folder and not folder.is_symlink())
    check({p.name for p in folder.iterdir()} == set(FILES))
    for name, digest in FILES.items():
        path = folder / name
        check(path.is_file() and path.resolve() == path and not path.is_symlink())
        with path.open("rb") as source:
            check(hashlib.file_digest(source, "sha256").hexdigest() == digest)


class Encoder:
    """Frozen, mask-aware pooling of the final four transformer layers."""

    def __init__(self, folder: Path):
        verify_assets(folder)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                          TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1",
                          TRANSFORMERS_VERBOSITY="error", DO_NOT_TRACK="1")
        import torch
        from transformers import BertModel, BertTokenizerFast

        torch.set_num_threads(2)
        torch.manual_seed(3112703)
        self.torch = torch
        model, details = BertModel.from_pretrained(
            folder, add_pooling_layer=False, use_safetensors=True, output_loading_info=True,
            attn_implementation="eager", local_files_only=True, trust_remote_code=False,
        )
        check(not any(details.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")))
        self.model = model.eval().requires_grad_(False).to(device="cpu", dtype=torch.float32)
        self.tokenizer = BertTokenizerFast.from_pretrained(str(folder), local_files_only=True)

    def __call__(self, items: list[str]) -> np.ndarray:
        # Single resident computation. The trial never accepts user text.
        check(type(items) is list and len(items) == 1 and type(items[0]) is str)
        check(0 < len(items[0]) <= 1500 and not re.search(r"[\d@:/\\]", items[0]))
        torch = self.torch
        with torch.inference_mode():
            tokens = self.tokenizer(items, padding="max_length", truncation=True, max_length=160,
                                    return_tensors="pt", return_token_type_ids=False, return_attention_mask=True)
            layers = self.model(**tokens, output_hidden_states=True, return_dict=True).hidden_states
            features = sum(layer.float() * .25 for layer in layers[-4:])
            mask = tokens["attention_mask"][:, :, None].float()
            pooled = (features * mask).sum(1) / mask.sum(1).clamp(min=1)
            vector = torch.nn.functional.normalize(pooled, dim=1).numpy().astype("<f2")
        check(vector.shape == (1, 768) and np.allclose(np.linalg.norm(vector.astype(float), axis=1), 1, atol=.003))
        return vector
