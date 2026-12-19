"""Training a student with ORBIT-KD.

:func:`build_trainer` assembles a run from its settings -- teacher cache, target
map, data, objective -- in a fixed order, and :class:`Trainer` runs the epochs.
Every component owns its own state; the trainer only wires them together.
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_scheduler

from orbit_kd.config import OrbitConfig
from orbit_kd.data.corpus import StudentCollate, TextWithTeacher, read_corpus
from orbit_kd.evaluation import Evaluator
from orbit_kd.models.export import save_student
from orbit_kd.utils.metrics import scalar_metrics
from orbit_kd.models.loading import Models, load_models, teacher_embedding_dim
from orbit_kd.method.objective import OrbitKD
from orbit_kd.utils.pooling import pool_sentence_embedding
from orbit_kd.training.records import RunRecorder, flatten_metrics
from orbit_kd.utils.runtime import StepTimer, mixed_precision, seed_everything, select_devices
from orbit_kd.method.target_map import TargetMap
from orbit_kd.data.teacher_cache import teacher_embeddings

log = logging.getLogger(__name__)

# Model loader: (config, student device, teacher device) -> Models.
ModelLoader = Callable[[OrbitConfig, torch.device, torch.device], Models]

# Steps excluded from the running step-time average (CUDA warmup, autotuning).
TIMING_WARMUP_STEPS = 10
# Sentences per forward pass when embedding the gauge calibration subset.
EMBED_BATCH_SIZE = 128


def _sync() -> None:
    """Wait for queued GPU work, so a wall-clock reading covers it."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class WallClock:
    """Wall-clock seconds of a run's phases, written to ``<save_dir>/timing.json``.

    Only measurements: nothing here touches the trajectory. Each reading
    synchronises the GPU first, so asynchronous kernels are charged to the phase
    that queued them.
    """

    def __init__(self) -> None:
        self.seconds: dict[str, Any] = {}
        self._origin = time.perf_counter()

    def start(self) -> float:
        _sync()
        return time.perf_counter()

    def add(self, key: str, started: float) -> float:
        _sync()
        elapsed = time.perf_counter() - started
        if isinstance(self.seconds.get(key), list):
            self.seconds[key].append(elapsed)
        else:
            self.seconds[key] = self.seconds.get(key, 0.0) + elapsed
        return elapsed

    def append(self, key: str, started: float) -> float:
        self.seconds.setdefault(key, [])
        return self.add(key, started)

    def write(self, save_dir: str | None) -> None:
        if not save_dir:
            return
        payload = {**self.seconds, "since_build_seconds": time.perf_counter() - self._origin}
        path = Path(save_dir) / "timing.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))


@torch.no_grad()
def embed_sentences(
    model: nn.Module,
    tokenizer,
    texts: Sequence[str],
    *,
    max_length: int,
    pooling: str,
    device: torch.device,
) -> torch.Tensor:
    """Pooled, L2-normalised final-layer embeddings of ``texts``, on the CPU.

    Runs in eval mode (no dropout) and restores the model's previous mode.
    """
    was_training = model.training
    model.eval()
    chunks = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        encoded = tokenizer(
            list(texts[start : start + EMBED_BATCH_SIZE]),
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)
        last = model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            return_dict=True,
        ).last_hidden_state
        pooled = pool_sentence_embedding(last, encoded["attention_mask"], pooling)
        chunks.append(F.normalize(pooled.float(), dim=-1).cpu())
    model.train(was_training)
    return torch.cat(chunks, dim=0)


class Trainer:
    """Runs the epochs of one ORBIT-KD run.

    Args:
        config: the run's settings.
        student: the student encoder, already on ``device``.
        tokenizer: the student's tokenizer.
        device: the student's device.
        texts: the corpus sentences.
        targets: the frozen ``[N, d_S]`` endpoint targets, in shared memory (the
            gauge refit rewrites them in place between epochs).
        teacher_topo: the unprojected ``[N, d_T]`` teacher cache the H0 term reads,
            or None when ``lambda_topo`` is 0.
        target_map: the fitted ``P_T``.
        evaluator: scores the student on the benchmarks.
        recorder: writes the run's records and checkpoints.
    """

    def __init__(
        self,
        config: OrbitConfig,
        *,
        student: nn.Module,
        tokenizer,
        device: torch.device,
        texts: Sequence[str],
        targets: torch.Tensor,
        teacher_topo: torch.Tensor | None,
        target_map: TargetMap,
        evaluator: Evaluator,
        recorder: RunRecorder,
        clock: WallClock | None = None,
    ):
        self.config = config
        self.student = student
        self.tokenizer = tokenizer
        self.device = device
        self.texts = list(texts)
        self.targets = targets
        self.target_map = target_map
        self.evaluator = evaluator
        self.recorder = recorder
        self.clock = clock or WallClock()

        self.loader = DataLoader(
            TextWithTeacher(self.texts, targets, teacher_topo),
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=StudentCollate(
                tokenizer,
                config.max_length,
                build_teacher_deaths=teacher_topo is not None,
                topo_batch_size=config.topo_batch_size,
            ),
            pin_memory=torch.cuda.is_available(),
            num_workers=config.num_workers,
            persistent_workers=config.num_workers > 0,
        )
        self.optimizer = optim.AdamW(student.parameters(), lr=config.learning_rate)
        self.scaler = GradScaler("cuda", enabled=torch.cuda.is_available())
        total_steps = len(self.loader) * config.epochs
        self.scheduler = get_scheduler(
            name="cosine_with_min_lr",
            optimizer=self.optimizer,
            num_warmup_steps=int(total_steps * config.warmup_ratio),
            num_training_steps=total_steps,
            scheduler_specific_kwargs={
                "min_lr_rate": config.min_lr / config.learning_rate
            },
        )
        # ORBIT-KD holds no parameters of its own: the targets are fitted and frozen
        # before training, so nothing is added to the optimizer and the deployed
        # student is the unmodified encoder.
        self.criterion = OrbitKD(
            lambda_end=config.lambda_end,
            lambda_topo=config.lambda_topo,
            topo_batch_size=config.topo_batch_size,
            pooling=config.student_pooling,
            eps_norm=config.eps_norm,
        ).to(device)

        self.global_step = 0
        self.last_epoch_metrics: dict[str, Any] = {}
        self._diagnostics_now = False
        self._grad_stats: torch.Tensor | None = None
        self._step_times: list[float] = []
        self._recent_step_times: deque = deque(maxlen=50)
        log.info(
            f"Training samples: {len(self.texts)}, batches per epoch: {len(self.loader)}"
        )

    # ----------------------------------------------------------------- the step

    def _embed(self, texts: Sequence[str]) -> torch.Tensor:
        return embed_sentences(
            self.student,
            self.tokenizer,
            texts,
            max_length=self.config.max_length,
            pooling=self.config.student_pooling,
            device=self.device,
        )

    def train_step(self, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        """One optimizer step: forward, L_total, backward, step, schedule."""
        batch = {
            key: batch[key].to(self.device, non_blocking=True)
            for key in (
                "input_ids",
                "attention_mask",
                "teacher_cls",
                "teacher_topo",
                "teacher_deaths",
            )
            if key in batch
        }
        self.optimizer.zero_grad(set_to_none=True)
        with mixed_precision():
            output = self.student(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                output_hidden_states=True,
                return_dict=True,
            )
            loss, metrics = self.criterion(
                hidden_states=output.hidden_states,
                teacher=batch["teacher_cls"],
                attention_mask=batch["attention_mask"],
                teacher_topo=batch.get("teacher_topo"),
                teacher_deaths=batch.get("teacher_deaths"),
            )
            loss = loss.float()
        return loss, {**metrics, **self._optimizer_step(loss)}

    def _optimizer_step(self, loss: torch.Tensor) -> dict[str, float]:
        """Backward, step under the grad scaler, and advance the LR schedule.

        Returns the step's gradient norm on the steps the diagnostic stride lands
        on. The epoch's gradient statistics are accumulated on the device regardless
        and read back once, so a run that skipped steps to non-finite gradients says
        so in its epoch record.
        """
        self.scaler.scale(loss).backward()
        # Unscaled here rather than inside scaler.step() so the gradient can be read
        # at its true magnitude; step() sees it is already unscaled.
        self.scaler.unscale_(self.optimizer)
        grad_norm = self._grad_global_norm()
        self._accumulate_grad_stats(grad_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        return scalar_metrics(grad_norm=grad_norm) if self._diagnostics_now else {}

    def _grad_global_norm(self) -> torch.Tensor:
        """L2 norm of the whole gradient, as a device tensor (no synchronisation)."""
        grads = [
            parameter.grad
            for group in self.optimizer.param_groups
            for parameter in group["params"]
            if parameter.grad is not None
        ]
        if not grads:
            return torch.zeros((), device=self.device)
        return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))

    def _accumulate_grad_stats(self, grad_norm: torch.Tensor) -> None:
        """Running ``[sum of finite norms, non-finite steps, finite steps]``.

        A non-finite gradient is exactly the condition GradScaler skips the step on,
        so this counts skipped steps without a stalling ``get_scale()`` read.
        """
        finite = torch.isfinite(grad_norm)
        norm = grad_norm.float()
        update = torch.stack(
            [
                torch.where(finite, norm, torch.zeros_like(norm)),
                (~finite).float(),
                finite.float(),
            ]
        )
        self._grad_stats = update if self._grad_stats is None else self._grad_stats + update

    def _read_grad_stats(self) -> dict[str, float]:
        """Drain the epoch's gradient accumulator: one read for the whole epoch."""
        if self._grad_stats is None:
            return {}
        total, nonfinite, finite = self._grad_stats.tolist()
        self._grad_stats = None
        return {
            "grad_norm_mean": total / finite if finite else float("nan"),
            "grad_steps_skipped": nonfinite,
            "grad_steps_taken": finite,
        }

    # ---------------------------------------------------------------- the epoch

    def train_epoch(self, epoch: int) -> float:
        """One pass over the corpus. Returns the example-weighted mean loss and
        leaves the epoch's record in :attr:`last_epoch_metrics`."""
        cfg = self.config
        self.student.train()
        total_loss = 0.0
        n_items = 0
        # A diagnostic that only fires on a stride is present on some steps only,
        # so its epoch mean is divided by the examples it was measured on.
        metric_totals: dict[str, float] = {}
        metric_items: dict[str, int] = {}
        peak_memory_mb = 0.0
        self._grad_stats = None
        # Per-step records, buffered and written once at the end of the epoch.
        step_records: list[dict] = []
        timer = StepTimer()
        timed = 0  # steps whose duration has been read back so far

        progress = tqdm(self.loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}")
        for step, batch in enumerate(progress):
            # Decided before the step so the criterion and the optimizer step agree
            # on whether this is a measured one. It never changes the gradient.
            self._diagnostics_now = (
                cfg.diag_every > 0 and self.global_step % cfg.diag_every == 0
            )
            self.criterion.diagnostics = self._diagnostics_now

            timer.start()
            loss, metrics = self.train_step(batch)
            timer.stop()
            for seconds in timer.take_new():
                if timed >= TIMING_WARMUP_STEPS:
                    self._step_times.append(seconds)
                    self._recent_step_times.append(seconds)
                timed += 1
            self.global_step += 1
            if self.recorder.wandb_run is not None:
                self.recorder.wandb_log(
                    {
                        "train/epoch": epoch + 1,
                        "train/global_step": self.global_step,
                        "train/step_seconds": (
                            self._recent_step_times[-1]
                            if self._recent_step_times
                            else 0.0
                        ),
                        **flatten_metrics("train", metrics),
                    },
                    step=self.global_step,
                )

            batch_size = batch["input_ids"].size(0)
            loss_value = loss.item()
            total_loss += loss_value * batch_size
            n_items += batch_size
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    metric_totals[key] = (
                        metric_totals.get(key, 0.0) + float(value) * batch_size
                    )
                    metric_items[key] = metric_items.get(key, 0) + batch_size

            step_records.append(
                {
                    "run_id": self.recorder.run_id,
                    "method": "orbit",
                    "seed": cfg.seed,
                    "epoch": epoch + 1,
                    "global_step": self.global_step,
                    "step": step,
                    "batch_size": int(batch_size),
                    "loss": float(loss_value),
                    # Filled in once the epoch's event timings have been drained.
                    "step_seconds": 0.0,
                    # scheduler.step() has run, so this is the next step's rate.
                    "lr_next": float(self.optimizer.param_groups[0]["lr"]),
                    **{
                        key: float(value)
                        for key, value in metrics.items()
                        if isinstance(value, (int, float))
                    },
                }
            )
            peak_memory_mb = max(peak_memory_mb, self._memory_postfix(progress, step, total_loss / n_items, metrics))

        avg_loss = total_loss / max(1, n_items)
        # The one synchronisation of the epoch: every step's duration.
        epoch_step_times = timer.finish()
        for record, seconds in zip(step_records, epoch_step_times):
            record["step_seconds"] = float(seconds)
        self.recorder.log_steps(step_records)

        epoch_means = {
            key: value / max(1, metric_items.get(key, n_items))
            for key, value in metric_totals.items()
        }
        if epoch_means:
            shown = ["loss_total"] if "loss_total" in epoch_means else []
            shown += sorted(k for k in epoch_means if k not in shown)
            body = "  ".join(f"{k}={epoch_means[k]:.4f}" for k in shown)
            log.info(f"[Epoch {epoch + 1}] mean over {n_items} examples: {body}")

        self.last_epoch_metrics = {
            "epoch": epoch + 1,
            "loss": avg_loss,
            "mean_step_seconds": (
                sum(epoch_step_times) / len(epoch_step_times) if epoch_step_times else 0.0
            ),
            "peak_memory_mb": peak_memory_mb,
            **self._read_grad_stats(),
            **epoch_means,
        }
        skipped = self.last_epoch_metrics.get("grad_steps_skipped", 0.0)
        if skipped:
            taken = self.last_epoch_metrics.get("grad_steps_taken", 0.0)
            log.warning(
                f"[Epoch {epoch + 1}] GradScaler skipped {skipped:.0f} of "
                f"{skipped + taken:.0f} steps on non-finite gradients"
            )
        return avg_loss

    def _memory_postfix(self, progress, step: int, avg_loss: float, metrics: dict) -> float:
        """Update the progress bar; return the step's peak allocated GPU memory (MB)."""
        peak = 0.0
        memory = {}
        for index in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(index) / 1024**2
            reserved = torch.cuda.memory_reserved(index) / 1024**2
            peak = max(peak, allocated)
            memory[f"gpu{index}"] = f"{allocated:.0f}/{reserved:.0f}MB"
        postfix = {"avg_loss": f"{avg_loss:.4f}", **memory}
        if step >= TIMING_WARMUP_STEPS and self._step_times:
            mean = sum(self._step_times) / len(self._step_times)
            recent = sum(self._recent_step_times) / len(self._recent_step_times)
            postfix.update(
                {
                    "ms/step": f"{mean * 1000:.1f}",
                    "ms/step(ma)": f"{recent * 1000:.1f}",
                    "it/s": f"{1.0 / recent:.2f}",
                }
            )
            postfix.update(
                {k: f"{v:.4f}" for k, v in metrics.items() if k != "loss_total"}
            )
        progress.set_postfix(postfix)
        return peak

    def refit_gauge(self, epoch: int) -> dict[str, Any] | None:
        """Refit ``R`` against the current student and rewrite the targets in place."""
        stats = self.target_map.refit(self.targets, self._embed, epoch)
        if stats is not None:
            self.recorder.log({"stage": "gauge_refit", "gauge": stats})
            self._save_target_map()
        return stats

    def _save_target_map(self) -> None:
        if self.config.save_dir:
            self.target_map.save(
                f"{self.config.save_dir}/teacher_projection.pt",
                teacher_model=self.config.teacher_model,
                gauge_refit_every=self.config.gauge_refit_every,
            )

    # ------------------------------------------------------------------ the run

    def evaluate(self, split: str, title: str | None = None) -> dict[str, Any]:
        return self.evaluator.evaluate(self.student, self.tokenizer, split, title=title)

    def train(self) -> dict[str, Any]:
        """Every epoch, the gauge refits, the per-epoch evaluations, the checkpoints
        and the final test evaluation. Returns the final test results.

        A failed per-epoch evaluation only warns: it is a report on the run, not part
        of it. The final test evaluation is the run's result, so a failure there
        propagates -- after the weights are saved.
        """
        cfg = self.config
        log.info(
            f"Training {cfg.student_model} from {cfg.teacher_model}: "
            f"{cfg.epochs} epochs, batch size {cfg.batch_size}, lr {cfg.learning_rate}"
        )
        split = "validation" if cfg.heldout_eval else "test"
        self.recorder.log(
            {"stage": "setup", "setup": {"projection": self.target_map.summary(cfg.gauge_refit_every)}}
        )

        clock = self.clock
        epoch_results = None
        for epoch in range(cfg.epochs):
            started = clock.start()
            self.train_epoch(epoch)
            clock.append("train_epoch_seconds", started)
            epoch_results = None
            refit = cfg.gauge_refit_every
            if refit > 0 and (epoch + 1) % refit == 0 and epoch + 1 < cfg.epochs:
                started = clock.start()
                self.refit_gauge(epoch)
                clock.append("gauge_refit_seconds", started)
            if cfg.eval_every and (epoch + 1) % cfg.eval_every == 0:
                started = clock.start()
                epoch_results = self._evaluate_epoch(split, epoch)
                clock.append("epoch_eval_seconds", started)
            # Keyed by the split that ran, so a reader of metrics.jsonl never has
            # to guess which data a per-epoch number came from.
            self.recorder.log({"train": self.last_epoch_metrics, split: epoch_results})
            if (epoch + 1) % cfg.save_every == 0:
                started = clock.start()
                self.recorder.save_checkpoint(self.student, epoch)
                clock.add("checkpoint_seconds", started)

        started = clock.start()
        self.recorder.save_checkpoint(self.student, cfg.epochs - 1)
        self.export_student()
        clock.add("checkpoint_seconds", started)
        final_started = clock.start()
        # The last epoch already scored the test split on these same weights
        # whenever the cadence lands on it.
        if split == "test" and epoch_results is not None and cfg.epochs % cfg.eval_every == 0:
            log.info("Reusing the final epoch's test evaluation")
            final = epoch_results
        else:
            if split == "validation" and epoch_results is None:
                # The last epoch was not validated (off-cadence, or the pass failed),
                # so any thresholds on hand were selected on earlier weights: select
                # them again on the weights the test is about to score.
                self.evaluator.pair_thresholds = None
            validation = self.evaluator.ensure_pair_thresholds(self.student, self.tokenizer)
            if validation is not None:
                self.recorder.log({"validation": validation})
            final = self.evaluate("test", title="FINAL TEST")
        clock.add("final_eval_seconds", final_started)
        if self.recorder.wandb_run is not None:
            self.recorder.wandb_log(flatten_metrics("test", final), step=self.global_step)
        self.recorder.log({"test": final})
        clock.write(cfg.save_dir)
        return final

    def export_student(self) -> None:
        """Write the final student to ``<save_dir>/student`` as a transformers /
        sentence-transformers model directory (see :mod:`orbit_kd.models.export`)."""
        if not self.config.save_dir:
            return
        if not hasattr(self.student, "save_pretrained"):
            log.warning("The student is not a transformers model; not exporting it")
            return
        save_student(
            self.student,
            self.tokenizer,
            f"{self.config.save_dir}/student",
            pooling=self.config.student_pooling,
            max_length=self.config.max_length,
            metadata={
                "student_model": self.config.student_model,
                "teacher_model": self.config.teacher_model,
                "epoch": self.config.epochs,
                "run_id": self.recorder.run_id,
            },
        )

    def _evaluate_epoch(self, split: str, epoch: int) -> dict[str, Any] | None:
        try:
            results = self.evaluate(split, title=f"{split.upper()} - EPOCH {epoch + 1}")
        except Exception as error:  # a report on the run, not part of it
            log.warning(f"{split} evaluation after epoch {epoch + 1} failed: {error}")
            return None
        if self.recorder.wandb_run is not None:
            self.recorder.wandb_log(flatten_metrics(split, results), step=self.global_step)
        return results

    def close(self) -> None:
        self.recorder.close()


def build_trainer(
    config: OrbitConfig, *, load: ModelLoader = load_models
) -> Trainer:
    """Assemble a run: check the evaluation data, seed, load the models, build (or
    load) the teacher cache, fit the target map, and release the teacher.

    ``load`` builds the models; tests pass stub encoders through it. The order of
    the steps is fixed, because every seeded draw depends on it.
    """
    evaluator = Evaluator(
        config.data_dir,
        pooling=config.student_pooling,
        heldout=config.heldout_eval,
    )
    # Before anything expensive: a missing benchmark would otherwise surface at the
    # final evaluation, after training.
    evaluator.check_data()
    recorder = RunRecorder(config)
    clock = WallClock()

    seed_everything(config.seed)
    student_device, teacher_device = select_devices()
    started = clock.start()
    models = load(config, student_device, teacher_device)
    clock.add("load_models_seconds", started)

    log.info(f"Loading training data from: {config.train_data}")
    texts = read_corpus(config.train_data)
    started = clock.start()
    teacher = teacher_embeddings(
        config,
        texts,
        models.teacher,
        models.teacher_tokenizer,
        teacher_device,
        teacher_dim=teacher_embedding_dim(config, models.teacher),
    )
    clock.add("teacher_cache_seconds", started)
    # The H0 term compares point-cloud shapes, so it needs no shared basis: it reads
    # the teacher *before* P_T narrows it to d_S.
    teacher_topo = (
        teacher.clone().contiguous().share_memory_()
        if config.lambda_topo > 0
        else None
    )

    def embed(batch: Sequence[str]) -> torch.Tensor:
        return embed_sentences(
            models.student,
            models.student_tokenizer,
            batch,
            max_length=config.max_length,
            pooling=config.student_pooling,
            device=student_device,
        )

    started = clock.start()
    student_dim = int(models.student.config.hidden_size)
    target_map, targets = TargetMap.fit(
        teacher,
        texts,
        student_dim=student_dim,
        embed_student=embed,
        gauge_align=config.gauge_align,
        gauge_align_samples=config.gauge_align_samples,
        eps=config.eps_norm,
    )
    clock.add("target_map_fit_seconds", started)
    # The gauge refit rewrites the targets in place between epochs; persistent
    # DataLoader workers only see that through shared memory.
    targets = targets.contiguous().share_memory_()

    # The cache exists, so the teacher is never run again: free its memory.
    models.teacher = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    trainer = Trainer(
        config,
        student=models.student,
        tokenizer=models.student_tokenizer,
        device=student_device,
        texts=texts,
        targets=targets,
        teacher_topo=teacher_topo,
        target_map=target_map,
        evaluator=evaluator,
        recorder=recorder,
        clock=clock,
    )
    trainer._save_target_map()
    recorder.start_wandb()
    recorder.dump_config()
    return trainer
