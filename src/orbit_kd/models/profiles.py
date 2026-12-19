"""Model-specific embedding conventions used by training and evaluation.

Most checkpoints in this project expose token states and use one of the generic
pooling rules in :mod:`orbit_kd.utils.pooling`.  A few embedding checkpoints instead expose
their published sentence-vector API.  Keeping those differences here prevents a
model from loading successfully while silently being scored with the wrong vector.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from orbit_kd.utils.pooling import pool_sentence_embedding

MODEL_PROFILES = {
    "huawei-noah/TinyBERT_General_4L_312D": {"pooling": "cls"},
    "Qwen/Qwen3-Embedding-8B": {"pooling": "last_token"},
    "tencent/WeMM-Embedding-9B": {
        "pooling": "native",
        "native_backend": "wemm",
    },
    "nvidia/NV-Embed-v2": {
        "pooling": "native",
        "native_backend": "nv_embed",
    },
}


def model_profile(model_name: str) -> dict:
    """Return a copy so callers cannot mutate the process-wide registry."""
    return dict(MODEL_PROFILES.get(model_name, {}))


def native_backend(model_name: str) -> str | None:
    return MODEL_PROFILES.get(model_name, {}).get("native_backend")


class RolePrefixTokenizer:
    """Tokenizer proxy implementing a model's query/document prefix protocol.

    Ordinary calls use the query prefix. Retrieval asks for the document role
    explicitly through :meth:`encode_for_role`.
    """

    def __init__(self, tokenizer, query_prefix: str = "", document_prefix: str = ""):
        self.tokenizer = tokenizer
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix

    def __getattr__(self, name):
        # During unpickling ``tokenizer`` is assigned after Python probes special
        # attributes; using object.__getattribute__ avoids recursive delegation.
        tokenizer = object.__getattribute__(self, "tokenizer")
        return getattr(tokenizer, name)

    @staticmethod
    def _as_prefixed(texts, prefix: str):
        if isinstance(texts, str):
            return prefix + texts
        return [prefix + str(text) for text in texts]

    def encode_for_role(self, texts, role: str, **kwargs):
        prefix = self.document_prefix if role == "document" else self.query_prefix
        return self.tokenizer(self._as_prefixed(texts, prefix), **kwargs)

    def __call__(self, texts, **kwargs):
        return self.encode_for_role(texts, "query", **kwargs)


def tokenizer_for_model(tokenizer, model_name: str):
    profile = model_profile(model_name)
    query = profile.get("query_prefix", "")
    document = profile.get("document_prefix", query)
    if not query and not document:
        return tokenizer
    return RolePrefixTokenizer(tokenizer, query, document)


class PooledEncoder(nn.Module):
    """Expose a model's configured sentence vector as ``{"pooled": tensor}``."""

    def __init__(self, backbone: nn.Module, pooling: str):
        super().__init__()
        if pooling == "native":
            raise ValueError("native models need their published text encoder API")
        self.backbone = backbone
        self.pooling = pooling

    @property
    def device(self):
        return next(self.backbone.parameters()).device

    def forward(self, input_ids, attention_mask, **kwargs):
        output = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            **kwargs,
        )
        return {
            "pooled": pool_sentence_embedding(
                output.last_hidden_state, attention_mask, self.pooling
            )
        }


def encode_native_teacher_batch(
    model,
    processor,
    texts: Sequence[str],
    *,
    model_name: str,
    device: torch.device,
    max_length: int,
) -> torch.Tensor:
    """Use the checkpoint's published sentence-embedding API for one text batch."""
    backend = native_backend(model_name)
    if backend == "nv_embed":
        # NV-Embed's latent-attention pooler is only applied by ``encode``.
        return model.encode(list(texts), instruction="", max_length=max_length)
    if backend == "wemm":
        # WeMM pools and normalizes the hidden state at its <embedding> position.
        rendered = [
            processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": text}]}],
                tokenize=False,
                add_generation_prompt=False,
            )
            for text in texts
        ]
        encoded = processor(
            text=rendered,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        return model.embedding(**encoded)
    raise ValueError(f"{model_name!r} has no native embedding backend registered")
