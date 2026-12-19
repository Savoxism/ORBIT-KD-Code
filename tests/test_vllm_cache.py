"""The vLLM teacher cache: same tokens, rows and file as the transformers pass,
under its own name and identity. A fake engine stands in for vLLM."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from orbit_kd import OrbitConfig, cli
from orbit_kd.data.teacher_cache import (
    cache_filename,
    load_cached_embeddings,
    resolve_cache_path,
    corpus_digest,
    validate_cached_embeddings,
)
from orbit_kd.data.vllm_cache import build_vllm_cache, tokenize
from stubs import REPO_ROOT, BatchTokenizer, stub_models, write_corpus


class FakeLLM:
    """Embeds a row as (length, first id, last id, sum of ids): enough to tell
    order, truncation and pooling input apart."""

    def __init__(self):
        self.prompts = None

    def embed(self, prompts, use_tqdm=True):
        self.prompts = prompts
        return [
            SimpleNamespace(
                outputs=SimpleNamespace(
                    embedding=[
                        float(len(p["prompt_token_ids"])),
                        float(p["prompt_token_ids"][0]),
                        float(p["prompt_token_ids"][-1]),
                        float(sum(p["prompt_token_ids"])),
                    ]
                )
            )
            for p in prompts
        ]


def _config(tmp_path, **overrides):
    settings = dict(
        train_data=str(write_corpus(tmp_path, rows=12)),
        data_dir=str(REPO_ROOT / "data"),
        cache_dir=str(tmp_path / "cache"),
        save_dir=str(tmp_path / "ckpt"),
        epochs=1,
        batch_size=4,
        max_length=8,
        num_workers=0,
        gauge_align=False,
        teacher_backend="vllm",
    )
    settings.update(overrides)
    return OrbitConfig(**settings)


def test_hf_filenames_are_unchanged_and_vllm_gets_its_own():
    common = dict(
        teacher_model_name="Qwen/Qwen3-Embedding-0.6B",
        pooling_method="last_token",
        train_data_path="data/train_set/train_15k.csv",
        max_length=256,
        normalize=True,
        train_data_digest="48d210faccc5abcd",
    )
    hf = cache_filename(**common)
    assert hf == cache_filename(**common, backend="hf")
    vllm = cache_filename(**common, backend="vllm")
    assert vllm != hf and "__vllm__" in vllm and vllm.endswith(".pt")
    with pytest.raises(ValueError):
        cache_filename(**common, backend="onnx")


def test_cache_matches_the_transformers_tokens_and_rows(tmp_path):
    config = _config(tmp_path)
    llm = FakeLLM()
    tok = BatchTokenizer()
    path = build_vllm_cache(config, llm_factory=lambda cfg: llm, tokenizer=tok)
    assert path == resolve_cache_path(config, corpus_digest(config.train_data))
    texts = [f"row {i} of the training corpus" for i in range(12)]
    expected_ids = tokenize(tok, texts, config.max_length)
    # The engine gets exactly the truncated token ids, in corpus order.
    assert [p["prompt_token_ids"] for p in llm.prompts] == expected_ids
    assert all(len(ids) <= config.max_length for ids in expected_ids)
    embeddings, metadata = load_cached_embeddings(str(path))
    raw = torch.tensor(
        [[len(i), i[0], i[-1], sum(i)] for i in expected_ids], dtype=torch.float32
    )
    torch.testing.assert_close(embeddings, torch.nn.functional.normalize(raw, dim=-1))
    assert metadata["teacher_backend"] == "vllm" and metadata["rows"] == 12
    assert metadata["max_length"] == config.max_length


def test_second_build_finds_the_cache(tmp_path):
    config = _config(tmp_path)
    first = build_vllm_cache(config, llm_factory=lambda cfg: FakeLLM(), tokenizer=BatchTokenizer())

    def refuse(cfg):
        raise AssertionError("the engine must not start when the cache exists")

    assert build_vllm_cache(config, llm_factory=refuse, tokenizer=BatchTokenizer()) == first


def test_backends_never_stand_in_for_each_other(tmp_path):
    config = _config(tmp_path)
    path = build_vllm_cache(config, llm_factory=lambda cfg: FakeLLM(), tokenizer=BatchTokenizer())
    embeddings, metadata = load_cached_embeddings(str(path))
    with pytest.raises(ValueError, match="teacher_backend"):
        validate_cached_embeddings(
            embeddings, metadata, str(path), teacher_model_name=config.teacher_model,
            pooling_method=config.teacher_pooling, normalize=True, backend="hf",
        )
    # A tagged cache written before the field existed counts as a transformers one.
    legacy = {k: v for k, v in metadata.items() if k != "teacher_backend"}
    with pytest.raises(ValueError, match="teacher_backend"):
        validate_cached_embeddings(
            embeddings, legacy, str(path), teacher_model_name=config.teacher_model,
            pooling_method=config.teacher_pooling, normalize=True, backend="vllm",
        )
    validate_cached_embeddings(
        embeddings, legacy, str(path), teacher_model_name=config.teacher_model,
        pooling_method=config.teacher_pooling, normalize=True, backend="hf",
    )


def test_training_reads_the_vllm_cache_without_a_teacher(tmp_path):
    from orbit_kd.training.trainer import build_trainer

    config = _config(tmp_path, teacher_dtype="float32")

    def student_only(cfg, student_device, teacher_device):
        models = stub_models(cfg, student_device, teacher_device)
        models.teacher = None  # what load_models returns for a vLLM run
        return models

    # The stub teacher's width (16), so the config lookup is not needed.
    class Wide(FakeLLM):
        def embed(self, prompts, use_tqdm=True):
            out = super().embed(prompts)
            for o in out:
                o.outputs.embedding = (o.outputs.embedding * 4)[:16]
            return out

    build_vllm_cache(config, llm_factory=lambda cfg: Wide(), tokenizer=BatchTokenizer())
    import orbit_kd.training.trainer as trainer_module

    original = trainer_module.teacher_embedding_dim
    trainer_module.teacher_embedding_dim = lambda cfg, teacher: 16
    try:
        trainer = build_trainer(config, load=student_only)
    finally:
        trainer_module.teacher_embedding_dim = original
    assert trainer.targets.shape == (12, 8)


def test_training_without_the_vllm_cache_says_how_to_build_it(tmp_path):
    from orbit_kd.training.trainer import build_trainer

    config = _config(tmp_path)

    def student_only(cfg, student_device, teacher_device):
        models = stub_models(cfg, student_device, teacher_device)
        models.teacher = None
        return models

    import orbit_kd.training.trainer as trainer_module

    original = trainer_module.teacher_embedding_dim
    trainer_module.teacher_embedding_dim = lambda cfg, teacher: 16
    try:
        with pytest.raises(FileNotFoundError, match="orbit-kd cache --teacher_backend vllm"):
            build_trainer(config, load=student_only)
    finally:
        trainer_module.teacher_embedding_dim = original


def test_settings_and_cli():
    with pytest.raises(ValueError, match="native"):
        OrbitConfig(
            teacher_model="nvidia/NV-Embed-v2", teacher_pooling="native", teacher_backend="vllm"
        )
    assert OrbitConfig().teacher_backend == "hf"
    args = cli.build_parser().parse_args(["cache", "--teacher_backend", "vllm"])
    assert cli.config_from_args(args).teacher_backend == "vllm"
