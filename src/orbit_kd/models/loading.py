"""Loading the student and the teacher."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from transformers import AutoModel, AutoProcessor, AutoTokenizer
from transformers import __version__ as transformers_version

from orbit_kd.config import OrbitConfig
from orbit_kd.models.profiles import native_backend, tokenizer_for_model
from orbit_kd.utils.runtime import assert_module_parameters_finite

log = logging.getLogger(__name__)

DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class Models:
    """The two encoders of a run and their tokenizers.

    ``teacher`` is only needed to build the teacher cache; it is released as soon
    as the cache exists.
    """

    student: nn.Module
    student_tokenizer: Any
    teacher: nn.Module | None
    teacher_tokenizer: Any


def embedding_dim(model_config, model_name: str) -> int:
    """Hidden width of a model config, looking through a wrapped text_config."""
    dim = getattr(model_config, "hidden_size", None)
    if dim is None:
        text_config = getattr(model_config, "text_config", None)
        dim = getattr(text_config, "hidden_size", None)
    if dim is None:
        raise ValueError(f"Could not read an embedding dim from the config of {model_name}")
    return int(dim)


def _dtype_keyword() -> str:
    """transformers >= 5 renamed the loading keyword from torch_dtype to dtype."""
    try:
        major = int(transformers_version.split(".", maxsplit=1)[0])
    except (TypeError, ValueError):
        major = 4
    return "dtype" if major >= 5 else "torch_dtype"


def load_student(config: OrbitConfig, device: torch.device) -> tuple[nn.Module, Any]:
    """The student encoder and its tokenizer, on ``device``.

    transformers >= 5 loads a checkpoint in the dtype it was saved in. A student
    saved in fp16 (the jim12345 MiniLMv2 checkpoints are) would then train in fp16,
    and the GradScaler refuses to unscale fp16 gradients, so the student is loaded
    in ``student_dtype`` (fp32 by default); mixed precision comes from autocast.
    """
    tokenizer = AutoTokenizer.from_pretrained(config.student_model, use_fast=True)
    tokenizer = tokenizer_for_model(tokenizer, config.student_model)
    dtype = DTYPES[config.student_dtype]
    log.info(f"Loading student model: {config.student_model}")
    model = AutoModel.from_pretrained(config.student_model, **{_dtype_keyword(): dtype})
    model.to(device)
    loaded = next(model.parameters()).dtype
    if loaded != dtype:
        raise RuntimeError(
            f"Student loaded as {loaded} although {dtype} was requested; "
            "the checkpoint dtype leaked through the loader"
        )
    assert_module_parameters_finite(model, "Student model after load")
    return model, tokenizer


def load_teacher(config: OrbitConfig, device: torch.device) -> tuple[nn.Module, Any]:
    """The frozen teacher and its tokenizer (or processor), on ``device``."""
    name = config.teacher_model
    backend = native_backend(name)
    if backend == "wemm":
        tokenizer = AutoProcessor.from_pretrained(name, trust_remote_code=True)
    else:
        # NV-Embed's native ``encode`` owns tokenization, but its tokenizer is still
        # loaded for the cache metadata like every other teacher's.
        tokenizer = AutoTokenizer.from_pretrained(
            name, trust_remote_code=True, use_fast=True
        )

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if config.teacher_dtype in ("bfloat16", "float16"):
        kwargs[_dtype_keyword()] = DTYPES[config.teacher_dtype]
    if name == "nvidia/NV-Embed-v2":
        # NV-Embed-v2's remote model predates Transformers 5, whose loader expects
        # this mapping on every PreTrainedModel instance.
        from transformers import PreTrainedModel

        if not hasattr(PreTrainedModel, "all_tied_weights_keys"):
            PreTrainedModel.all_tied_weights_keys = {}

    log.info(f"Loading teacher model: {name}")
    model = AutoModel.from_pretrained(name, **kwargs)
    if name == "nvidia/NV-Embed-v2":
        # Transformers 5 removed DynamicCache.from_legacy_cache, which NV-Embed-v2's
        # older remote code enters only when KV caching is enabled. Sentence
        # embedding never reuses a KV cache.
        model.embedding_model.config.use_cache = False
    log.info(
        f"Teacher pooling: {config.teacher_pooling} "
        f"(dim {embedding_dim(model.config, name)})"
    )
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, tokenizer


def load_models(
    config: OrbitConfig, student_device: torch.device, teacher_device: torch.device
) -> Models:
    """Both encoders, refusing to load them onto a CPU.

    An encoder forward on CPU is hours for what a GPU does in minutes, and the only
    way to end up there is a missing or invisible device.
    """
    if student_device.type == "cpu":
        raise RuntimeError(
            "No CUDA or MPS device is visible; refusing to load and train the "
            "encoders on CPU. Check CUDA_VISIBLE_DEVICES and the torch build."
        )
    student, student_tokenizer = load_student(config, student_device)
    if getattr(config, "teacher_backend", "hf") != "hf":
        # The cache comes from another backend, built beforehand: the transformers
        # teacher is never needed in the run.
        return Models(student, student_tokenizer, None, None)
    teacher, teacher_tokenizer = load_teacher(config, teacher_device)
    return Models(student, student_tokenizer, teacher, teacher_tokenizer)


def teacher_embedding_dim(config, teacher: nn.Module | None) -> int:
    """The teacher's width: from the loaded model, else from its config alone."""
    if teacher is not None:
        return embedding_dim(teacher.config, config.teacher_model)
    from transformers import AutoConfig

    return embedding_dim(
        AutoConfig.from_pretrained(config.teacher_model, trust_remote_code=True),
        config.teacher_model,
    )
