"""The frozen teacher interface ``P_T = P_PCA R`` and its epoch-wise gauge refit.

:class:`TargetMap` owns everything about the map: the PCA factor fitted once on
the teacher cache, the Procrustes gauge ``R`` fitted against the untrained student,
the fixed calibration subset every refit reuses, and the history of those refits.
None of it is needed at inference.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from orbit_kd.method.projection import (
    calibration_index,
    fit_gauge_alignment,
    fit_pca_projection,
    project_teacher_embeddings,
    retained_energy,
    rotation_change,
)

log = logging.getLogger(__name__)

# Sentences -> the student's pooled, L2-normalised final-layer embeddings.
EmbedFn = Callable[[Sequence[str]], torch.Tensor]


class TargetMap:
    """``P_T = P_PCA R`` (Eq. 8), mapping cached teacher embeddings to ``d_S``.

    Build it with :meth:`fit`, which also returns the targets. :meth:`refit`
    re-estimates ``R`` against the current student and rewrites those targets in
    place; the PCA factor and the calibration subset never change.
    """

    def __init__(
        self,
        *,
        projection: torch.Tensor,
        mean: torch.Tensor,
        explained_energy: float,
        teacher_dim: int,
        student_dim: int,
        eps: float,
        targets_pca: torch.Tensor | None = None,
        rotation: torch.Tensor | None = None,
        calibration: torch.Tensor | None = None,
        calibration_texts: list[str] | None = None,
        history: list[dict[str, Any]] | None = None,
    ):
        self.projection = projection
        self.mean = mean
        self.explained_energy = float(explained_energy)
        self.teacher_dim = int(teacher_dim)
        self.student_dim = int(student_dim)
        self.eps = float(eps)
        # Gauge state; all None when the run trains against raw PCA coordinates.
        self.targets_pca = targets_pca
        self.rotation = rotation
        self.initial_rotation = rotation
        self.calibration = calibration
        self.calibration_texts = calibration_texts
        self.history = history or []

    @property
    def rank(self) -> int:
        return min(self.teacher_dim, self.student_dim)

    @property
    def gauge_aligned(self) -> bool:
        return self.rotation is not None

    @classmethod
    def fit(
        cls,
        teacher: torch.Tensor,
        texts: Sequence[str],
        *,
        student_dim: int,
        embed_student: EmbedFn,
        gauge_align: bool = True,
        gauge_align_samples: int = 0,
        eps: float = 1e-12,
    ) -> tuple[TargetMap, torch.Tensor]:
        """Fit ``P_PCA`` on the teacher cache and ``R`` against the student.

        Args:
            teacher: the cached teacher embeddings, ``[N, d_T]``.
            texts: the corpus sentences, row-aligned with ``teacher``.
            student_dim: ``d_S``.
            embed_student: the untrained student's normalised sentence embeddings.
            gauge_align: fit ``R``; without it the targets are the PCA coordinates.
            gauge_align_samples: size of the calibration subset (0 = every row).

        Returns:
            ``(map, targets)`` with ``targets`` the normalised ``[N, d_S]`` endpoints.
        """
        teacher_dim = teacher.shape[-1]
        rank = min(student_dim, teacher_dim)
        compact, mean = fit_pca_projection(teacher, out_dim=rank)
        explained = retained_energy(teacher, compact)
        # Embed the rank-k target into the unchanged d_S-wide student space. When the
        # teacher is narrower than the student the unused coordinates are exactly
        # zero; the d_S x d_S gauge then orients this subspace without changing its
        # rank or Gram matrix.
        projection = F.pad(compact, (0, student_dim - rank)).contiguous()
        targets = project_teacher_embeddings(teacher, projection, eps=eps)

        if teacher_dim <= student_dim:
            log.info(
                f"Teacher dim {teacher_dim} <= student dim {student_dim}: P_T "
                "discards nothing (targets are re-coordinatised and re-normalized)"
            )
        else:
            # Eckart-Young: among all rank-d_S linear maps, PCA retains the largest
            # share of the cached embedding energy; a random rank-k subspace
            # retains about k/d_T.
            log.info(
                f"Fitted rank-{rank} pca teacher interface {teacher_dim} -> "
                f"{student_dim} (retains {explained:.1%} of cached embedding energy; "
                f"a random rank-{rank} subspace retains ~{rank / teacher_dim:.1%})"
            )

        target_map = cls(
            projection=projection,
            mean=mean,
            explained_energy=explained,
            teacher_dim=teacher_dim,
            student_dim=student_dim,
            eps=eps,
        )
        if not gauge_align:
            return target_map, targets

        # The calibration rows are selected exactly once; every refit reuses them.
        index = calibration_index(len(texts), int(gauge_align_samples))
        if len(index) < student_dim:
            log.warning(
                f"Gauge calibration has {len(index)} sentences for dimension "
                f"{student_dim}; the Procrustes cross-covariance is rank-deficient"
            )
        calibration_texts = [texts[i] for i in index.tolist()]
        rotation, stats = fit_gauge_alignment(
            targets[index], embed_student(calibration_texts)
        )
        target_map.targets_pca = targets.clone()
        target_map.rotation = rotation.detach().clone()
        target_map.initial_rotation = target_map.rotation
        target_map.calibration = index
        target_map.calibration_texts = calibration_texts
        target_map.history = [stats]
        targets = F.normalize(targets @ rotation, dim=-1, eps=eps)
        log.info(
            f"Fitted procrustes gauge rotation on the fixed calibration subset of "
            f"{stats['samples']} sentences: mean student-target cosine "
            f"{stats['cos_before']:+.3f} -> {stats['cos_after']:+.3f}"
        )
        # PR ~ 1 means the cross-covariance is rank-one and the gauge can only match
        # the two mean vectors, so a gauge that changes nothing on this pair is
        # predicted rather than surprising.
        log.info(
            f"Cross-covariance participation ratio {stats['participation_ratio']:.2f} "
            f"of {student_dim} (top singular share {stats['top_singular_share']:.3f})"
        )
        return target_map, targets

    @torch.no_grad()
    def refit(
        self, targets: torch.Tensor, embed_student: EmbedFn, epoch: int
    ) -> dict[str, Any] | None:
        """Re-estimate ``R`` against the *current* student and rewrite ``targets``
        in place (closed form, on the same calibration subset).

        With the student fixed this is the exact minimiser of the endpoint
        discrepancy over O(d_S), and with the map fixed the optimiser lowers it in
        theta. R is orthogonal, so the targets' Gram matrix is untouched: only the
        gauge moves, never the geometry. Returns the refit's statistics, or None
        when the run has no gauge.
        """
        if not self.gauge_aligned:
            return None
        student_now = embed_student(self.calibration_texts)
        rotation, stats = fit_gauge_alignment(
            self.targets_pca[self.calibration], student_now
        )
        # Cosine the student currently has against the targets it was trained on.
        previous = F.normalize(targets[self.calibration].float(), dim=-1)
        stats["cos_previous_gauge"] = float((previous * student_now).sum(dim=-1).mean())
        stats["epoch"] = epoch + 1
        # How far the frame moved since the last fit.
        stats.update(rotation_change(self.rotation, rotation))
        self.rotation = rotation.detach().clone()
        new_targets = F.normalize(self.targets_pca @ rotation, dim=-1, eps=self.eps)
        # How far the refit moved each target, averaged over the corpus. Unlike the
        # principal angles of R this is weighted by where the data lies: directions
        # the cross-covariance leaves unconstrained can turn freely without moving
        # any target.
        shift = (
            F.normalize(
                targets.to(device=new_targets.device, dtype=new_targets.dtype), dim=-1
            )
            * F.normalize(new_targets, dim=-1)
        ).sum(dim=-1)
        stats["target_shift_deg"] = float(
            torch.rad2deg(torch.arccos(shift.clamp(-1.0, 1.0))).mean()
        )
        targets.copy_(new_targets.to(targets.dtype))
        self.history.append(stats)
        log.info(
            f"Gauge refit after epoch {epoch + 1}: student-target cosine under the "
            f"previous R {stats['cos_previous_gauge']:+.4f} -> under the refit R "
            f"{stats['cos_after']:+.4f}"
        )
        return stats

    def summary(self, gauge_refit_every: int) -> dict[str, Any]:
        """What the run trained against, for the setup record in metrics.jsonl."""
        return {
            "teacher_dim": self.teacher_dim,
            "student_dim": self.student_dim,
            "projection_rank": self.rank,
            "explained_energy": self.explained_energy,
            "random_subspace_energy": self.rank / self.teacher_dim,
            "gauge_align": self.gauge_aligned,
            "gauge_refit_every": int(gauge_refit_every),
            "gauge_fit_samples": 0 if self.calibration is None else len(self.calibration),
            "gauge_subset_policy": "fixed_evenly_spaced",
            "gauge_stats": self.history[0] if self.history else None,
        }

    def save(self, path: str | Path, **extra: Any) -> None:
        """Write the map, so a run can be replayed exactly (``teacher_projection.pt``)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "projection": self.projection,
                "mean": self.mean,
                "student_dim": self.student_dim,
                "teacher_dim": self.teacher_dim,
                "projection_rank": self.rank,
                "explained_energy": self.explained_energy,
                "random_subspace_energy": self.rank / self.teacher_dim,
                "gauge_align": self.gauge_aligned,
                "gauge_fit_indices": self.calibration,
                "gauge_subset_policy": "fixed_evenly_spaced",
                # The last refit's R, and the initial one, which defines the first
                # epoch's targets.
                "gauge_matrix": self.rotation,
                "gauge_matrix_initial": self.initial_rotation,
                "gauge_stats": self.history[0] if self.history else None,
                "gauge_history": self.history,
                **extra,
            },
            path,
        )
