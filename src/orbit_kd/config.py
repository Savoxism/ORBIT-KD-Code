"""The settings of one ORBIT-KD run: the single source of the paper's recipe.

Every field has a default equal to the paper's setting, a help text, and exactly
one CLI flag of the same name (``orbit_kd.cli`` builds the parser from the
fields). All validation happens in :meth:`OrbitConfig.validate`, which runs on
construction, so a contradictory setting is refused before any model loads rather
than hours into a run.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

from orbit_kd.models.profiles import native_backend

POOLINGS = ("last_token", "mean", "cls")
TEACHER_POOLINGS = (*POOLINGS, "native")
DTYPES = ("float32", "float16", "bfloat16")
WANDB_MODES = ("online", "offline", "disabled")
TEACHER_BACKENDS = ("hf", "vllm")


def _setting(default, help: str, **extra) -> Any:
    return field(default=default, metadata={"help": help, **extra})


@dataclass
class OrbitConfig:
    """Settings of one run. Defaults are the paper's recipe for pair (c)."""

    # --- models ----------------------------------------------------------------
    teacher_model: str = _setting(
        "Qwen/Qwen3-Embedding-0.6B", "Teacher: Hugging Face model ID or local path"
    )
    teacher_pooling: str = _setting(
        "last_token",
        "Pooling of the teacher sentence vector, applied once at cache time: "
        "last_token for Qwen3-Embedding, cls for BGE-M3, native for NV-Embed-v2 "
        "and WeMM-Embedding-9B",
        choices=TEACHER_POOLINGS,
    )
    teacher_dtype: str = _setting(
        "bfloat16", "Parameter dtype of the teacher", choices=DTYPES
    )
    student_model: str = _setting(
        "nreimers/MiniLMv2-L6-H384-distilled-from-BERT-Base",
        "Student: Hugging Face model ID or local path",
    )
    student_pooling: str = _setting(
        "cls",
        "Pooling of the student sentence vector, in training and evaluation",
        choices=("cls", "mean"),
    )
    student_dtype: str = _setting(
        "float32",
        "Parameter dtype of the student; mixed precision comes from autocast",
        choices=DTYPES,
    )

    # --- data ------------------------------------------------------------------
    train_data: str = _setting(
        "data/train_set/train_15k.csv",
        "Training corpus: a CSV file whose 'text' column holds the sentences",
    )
    data_dir: str = _setting(
        "data", "Root of the evaluation benchmarks (data/{train,val,test}_set)"
    )
    max_length: int = _setting(256, "Maximum sequence length in training")

    # --- teacher cache ---------------------------------------------------------
    cache_dir: str | None = _setting(
        None,
        "Shared directory for teacher caches. The filename is derived from the "
        "teacher, pooling, max_length and the corpus contents, so runs of the same "
        "pair reuse one cache and different pairs never collide. Wins over "
        "--cache_path",
    )
    cache_path: str = _setting(
        "cache/teacher_train.pt", "Single teacher-cache file, used without --cache_dir"
    )
    cache_batch_size: int = _setting(
        128, "Batch size of the one-off teacher pass (0 = --batch_size)"
    )
    teacher_backend: str = _setting(
        "hf",
        "What computes the teacher cache: hf (transformers, in the run) or vllm "
        "(built beforehand by `orbit-kd cache --teacher_backend vllm` in an "
        "environment with vLLM). The two caches never stand in for each other",
        choices=TEACHER_BACKENDS,
    )
    vllm_gpu_memory_utilization: float = _setting(
        0.9, "Share of the GPU vLLM may take while building the cache"
    )

    # --- objective -------------------------------------------------------------
    lambda_end: float = _setting(1.0, "Weight of the endpoint loss L_end")
    lambda_topo: float = _setting(
        0.5, "Weight of the H0 topological loss L_H0 (0 switches it off)"
    )
    topo_batch_size: int = _setting(
        0,
        "Rows per H0 diagram: 0 = the training batch; b >= 2 splits every batch "
        "into B // b clouds of b rows",
    )
    gauge_align: bool = _setting(
        True,
        "Procrustes-align the PCA targets to the untrained student "
        "(P_T = P_PCA R); --no-gauge_align trains against raw PCA coordinates",
    )
    gauge_align_samples: int = _setting(
        0,
        "Size of the gauge calibration subset, selected once and reused by every "
        "refit (0 = the whole corpus)",
    )
    gauge_refit_every: int = _setting(
        1, "Refit the gauge against the current student every N epochs (0 = never)"
    )

    # --- optimisation ----------------------------------------------------------
    batch_size: int = _setting(128, "Training batch size")
    epochs: int = _setting(5, "Training epochs")
    learning_rate: float = _setting(7e-5, "Peak learning rate (AdamW)")
    min_lr: float = _setting(2e-6, "Floor of the cosine learning-rate schedule")
    warmup_ratio: float = _setting(0.06, "Share of the steps spent on warmup")
    eps_norm: float = _setting(1e-12, "Floor of every L2 normalisation")
    seed: int = _setting(42, "Random seed")
    num_workers: int = _setting(2, "DataLoader workers")

    # --- evaluation ------------------------------------------------------------
    eval_every: int = _setting(
        1, "Evaluate every N epochs (0 = only the final test evaluation)"
    )
    heldout_eval: bool = _setting(
        False,
        "Held-out protocol: evaluate validation per epoch, select the pair "
        "thresholds there, and score test once after training. Without it the "
        "test split is scored directly and the pair threshold is swept on it",
    )

    # --- outputs ---------------------------------------------------------------
    save_dir: str = _setting("checkpoints/orbit", "Directory of the run's outputs")
    save_every: int = _setting(
        1, "Save the student every N epochs; the last epoch is always saved"
    )
    diag_every: int = _setting(
        50,
        "Stride of the expensive diagnostics (per-term gradient norms, effective "
        "ranks, H0 residual); 0 disables them. They never change the trajectory",
    )
    use_wandb: bool = _setting(False, "Log to Weights & Biases")
    wandb_project: str = _setting("orbit-kd", "W&B project (env: WANDB_PROJECT)")
    wandb_run_name: str | None = _setting(None, "W&B run name (env: WANDB_RUN_NAME)")
    wandb_mode: str = _setting(
        "online", "W&B mode (env: WANDB_MODE)", choices=WANDB_MODES
    )

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` listing every setting that cannot work."""
        problems = []

        def check(condition: bool, message: str) -> None:
            if not condition:
                problems.append(message)

        for item in dataclasses.fields(self):
            choices = item.metadata.get("choices")
            value = getattr(self, item.name)
            if choices is not None and value not in choices:
                problems.append(f"{item.name}={value!r} is not one of {choices}")

        native = native_backend(self.teacher_model)
        check(
            (self.teacher_pooling == "native") == bool(native),
            f"{self.teacher_model} needs teacher_pooling "
            f"{'native' if native else 'last_token, mean or cls'}, "
            f"not {self.teacher_pooling!r}",
        )
        check(self.max_length > 0, "max_length must be positive")
        check(
            self.teacher_backend != "vllm" or self.teacher_pooling != "native",
            "teacher_backend vllm needs a pooled teacher (last_token, mean or cls); "
            "native-API teachers run through transformers only",
        )
        check(
            0 < self.vllm_gpu_memory_utilization <= 1,
            "vllm_gpu_memory_utilization must lie in (0, 1]",
        )
        check(self.cache_batch_size >= 0, "cache_batch_size must be >= 0")
        check(self.lambda_end >= 0, "lambda_end must be non-negative")
        check(self.lambda_topo >= 0, "lambda_topo must be non-negative")
        check(
            self.topo_batch_size == 0 or self.topo_batch_size >= 2,
            "topo_batch_size must be 0 (one diagram per batch) or >= 2",
        )
        check(
            self.gauge_align_samples == 0 or self.gauge_align_samples >= 2,
            "gauge_align_samples must be 0 (whole corpus) or >= 2",
        )
        check(self.gauge_refit_every >= 0, "gauge_refit_every must be >= 0")
        check(self.batch_size > 0, "batch_size must be positive")
        check(self.epochs > 0, "epochs must be positive")
        check(self.learning_rate > 0, "learning_rate must be positive")
        check(
            0 <= self.min_lr <= self.learning_rate,
            "min_lr must lie between 0 and learning_rate",
        )
        check(0 <= self.warmup_ratio < 1, "warmup_ratio must lie in [0, 1)")
        check(self.num_workers >= 0, "num_workers must be >= 0")
        check(self.eval_every >= 0, "eval_every must be >= 0")
        check(self.save_every > 0, "save_every must be positive")
        check(self.diag_every >= 0, "diag_every must be >= 0")

        if problems:
            raise ValueError(
                "Invalid ORBIT-KD settings:\n"
                + "\n".join(f"  - {problem}" for problem in problems)
            )

    def replace(self, **changes) -> OrbitConfig:
        """A copy with ``changes`` applied (and validated)."""
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def cache_pass_batch_size(self) -> int:
        """Batch size of the teacher pass: ``cache_batch_size``, else the training one."""
        return self.cache_batch_size or self.batch_size

    @property
    def pair_threshold_source(self) -> str:
        """The split the pair decision threshold is swept on."""
        return "validation" if self.heldout_eval else "test"
