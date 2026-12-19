"""The teacher cache computed by vLLM instead of a transformers forward.

    orbit-kd cache --teacher_backend vllm --teacher_model Qwen/Qwen3-Embedding-4B \
        --teacher_pooling last_token --train_data data/train_set/train_100k.csv \
        --cache_dir runs/teacher_cache

vLLM pins its own torch and transformers, which differ from the versions the
paper's results were produced with (requirements.txt), so it lives in an
environment of its own (README, Teacher cache) and only this one-off pass runs
there. Training reads the file it writes with ``--teacher_backend vllm`` and never
imports vLLM.

What stays identical to the transformers pass (``teacher_cache``):

* the tokens: the teacher's own tokenizer with ``truncation=True`` and
  ``max_length`` encodes every sentence, and vLLM receives those token ids. vLLM's
  own truncation keeps the *last* tokens, which would change long rows;
* the pooling (LAST, CLS or MEAN over those tokens, read from the final hidden
  state) and the L2 normalisation of every row;
* the file: same format, row order and identity metadata, plus
  ``teacher_backend="vllm"`` -- which also enters the filename, so a vLLM cache and
  a transformers cache of the same teacher and corpus sit side by side and a run
  only ever reads the one it asked for.

What differs: vLLM's kernels and batching. Both passes run the teacher in bf16, so
the two caches agree to bf16 rounding rather than bit for bit.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from orbit_kd.data.teacher_cache import (
    NORMALIZE_CACHE,
    cache_identity,
    corpus_digest,
    load_cached_embeddings,
    resolve_cache_path,
    save_cached_embeddings,
    validate_cached_embeddings,
)

log = logging.getLogger(__name__)

BACKEND = "vllm"
# teacher_pooling -> vLLM's sequence pooling type.
POOLING_TYPES = {"last_token": "LAST", "cls": "CLS", "mean": "MEAN"}

# (config) -> an object with vLLM's ``embed(prompts, use_tqdm=...)``; tests pass a fake.
LLMFactory = Callable[[Any], Any]


def _vllm_llm(config):
    """vLLM's offline engine for the teacher, as a raw pooled-embedding model."""
    from vllm import LLM
    from vllm.config import PoolerConfig

    return LLM(
        model=config.teacher_model,
        runner="pooling",
        dtype=config.teacher_dtype,
        max_model_len=int(config.max_length),
        gpu_memory_utilization=float(config.vllm_gpu_memory_utilization),
        seed=int(config.seed),
        trust_remote_code=True,
        # Raw pooled states: the cache is normalised here, as in the transformers pass.
        pooler_config=PoolerConfig(
            pooling_type=POOLING_TYPES[config.teacher_pooling], use_activation=False
        ),
    )


def tokenize(tokenizer, texts: Sequence[str], max_length: int) -> list[list[int]]:
    """The token ids the transformers pass feeds the teacher, one list per row."""
    encoded = tokenizer(
        list(texts), max_length=int(max_length), truncation=True, padding=False
    )
    return [list(map(int, ids)) for ids in encoded["input_ids"]]


def embed_with_llm(llm, token_ids: Sequence[list[int]]) -> torch.Tensor:
    """Pooled, L2-normalised float32 embeddings of the rows, in corpus order."""
    outputs = llm.embed(
        [{"prompt_token_ids": ids} for ids in token_ids], use_tqdm=True
    )
    if len(outputs) != len(token_ids):
        raise RuntimeError(f"vLLM returned {len(outputs)} embeddings for {len(token_ids)} rows")
    embeddings = torch.tensor(
        [list(output.outputs.embedding) for output in outputs], dtype=torch.float32
    )
    if NORMALIZE_CACHE:
        embeddings = F.normalize(embeddings, p=2, dim=-1)
    return embeddings


def build_vllm_cache(
    config,
    *,
    llm_factory: LLMFactory | None = None,
    tokenizer=None,
) -> Path:
    """Build (or find) the vLLM teacher cache of ``config`` and return its path."""
    from orbit_kd.data.corpus import read_corpus

    if getattr(config, "teacher_backend", None) != BACKEND:
        raise ValueError("build_vllm_cache needs teacher_backend='vllm'")
    if config.teacher_pooling not in POOLING_TYPES:
        raise ValueError(
            f"vLLM caches support teacher_pooling {tuple(POOLING_TYPES)}, "
            f"not {config.teacher_pooling!r}"
        )
    texts = read_corpus(config.train_data)
    digest = corpus_digest(config.train_data)
    path = resolve_cache_path(config, digest)
    identity = cache_identity(config, digest)

    if path.exists():
        embeddings, metadata = load_cached_embeddings(str(path))
        validate_cached_embeddings(
            embeddings,
            metadata,
            str(path),
            teacher_model_name=config.teacher_model,
            pooling_method=config.teacher_pooling,
            normalize=NORMALIZE_CACHE,
            rows=len(texts),
            max_length=int(config.max_length),
            train_data_digest=digest,
            backend=BACKEND,
        )
        log.info(f"vLLM teacher cache already built: {path} ({len(embeddings)} rows)")
        return path

    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            config.teacher_model, trust_remote_code=True, use_fast=True
        )
    token_ids = tokenize(tokenizer, texts, config.max_length)
    log.info(
        f"vLLM teacher pass: {config.teacher_model} ({config.teacher_pooling}, "
        f"{config.teacher_dtype}) over {len(texts)} rows of {config.train_data}"
    )
    started = time.perf_counter()
    llm = (llm_factory or _vllm_llm)(config)
    loaded = time.perf_counter()
    embeddings = embed_with_llm(llm, token_ids)
    encoded = time.perf_counter()

    try:
        import vllm

        version = vllm.__version__
    except ImportError:  # a test's fake engine
        version = None
    save_cached_embeddings(
        str(path),
        embeddings,
        {
            **identity,
            "train_data_path": str(config.train_data),
            "teacher_dtype": config.teacher_dtype,
            "vllm_version": version,
            "seconds_engine_start": round(loaded - started, 3),
            "seconds_encode": round(encoded - loaded, 3),
        },
    )
    log.info(
        f"Saved vLLM teacher cache to {path}: {tuple(embeddings.shape)}, engine start "
        f"{loaded - started:.1f} s, encode {encoded - loaded:.1f} s"
    )
    return path
