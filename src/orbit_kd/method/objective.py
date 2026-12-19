"""ORBIT-KD: endpoint distillation of sentence embeddings against a frozen teacher map.

The objective is L_end + L_H0: the student's final layer is anchored on the
teacher endpoint (Eq. 36) and the shape of each batch is matched to the teacher's
through its H0 persistence.

    L_total = lambda_end * L_end + lambda_topo * L_H0

The teacher targets arrive already mapped into the student's dimension by the
frozen ``P_T = P_PCA R`` of Eq. (8) and are read under a stop-gradient, so the
supervision is a fixed point on the unit hypersphere rather than a moving one.

Nothing here is a module with weights: training adds no parameters and inference
is exactly the unmodified student encoder.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from orbit_kd.method.topology import (
    chunk_count,
    h0_death_times,
    h0_loss_against_deaths,
    h0_topological_loss,
)
from orbit_kd.method.diagnostics import (
    batch_spread,
    effective_rank,
    grad_norms,
    gram_agreement,
)
from orbit_kd.utils.metrics import scalar_metrics
from orbit_kd.utils.pooling import pool_sentence_embedding

# Ground metric of both persistence diagrams on the unit sphere: the Euclidean
# (chord) distance sqrt(2 - 2cos).
TOPO_METRIC = "chord"


def _pool(
    hidden_state: torch.Tensor, attention_mask: torch.Tensor | None, method: str
) -> torch.Tensor:
    """Pool(.) of Eq. (7)."""
    if method == "mean" and attention_mask is None:
        return hidden_state.mean(dim=1)
    return pool_sentence_embedding(hidden_state, attention_mask, method)


class OrbitKD(nn.Module):
    """Endpoint distillation with an H0 shape term.

    Args:
        lambda_end: weight of the endpoint distillation loss L_end (Eq. 36).
        lambda_topo: weight of the topological term ``L_H0``. It matches the
            *shape* of the batch rather than its coordinates, so it is invariant to
            space width and reads the teacher's native geometry when
            ``teacher_topo`` is given. 0.5 is the recipe; 0 switches it off.
        topo_batch_size: rows in the point cloud the topological term reads. 0 -- the
            default -- makes that cloud the optimiser's batch, one diagram per step.
            Any other value ``b >= 2`` splits the batch into ``B // b`` disjoint
            clouds of ``b`` rows, averages their losses, and drops the ``B mod b``
            trailing rows from this term. It decouples the filtration scale from the
            batch size: ``L_H0`` compares ``b - 1`` death times, so ``b`` alone
            decides how far up the merge tree the term can see. A batch smaller than
            ``b`` (an epoch's tail) is read whole.
        pooling: pooling used to turn each layer's token states into a sentence vector.
        diagnostics: initial value of the :attr:`diagnostics` switch below.

    Attributes:
        diagnostics: when true, :meth:`forward` also reports the *tier 1*
            measurements -- per-term gradient norms, the batch's effective ranks and
            the H0 death-time bias. Each of those costs a backward through the loss
            head, a small SVD or a second minimum spanning
            tree respectively, which is a real fraction of a step on
            a 22M-parameter student, so the training loop flips this on a stride
            instead of leaving it on. Nothing it computes is differentiated through:
            switching it on does not move a seeded trajectory. The *tier 0*
            measurements next to it (spread, batch Gram agreement, the weighted
            per-term contributions and the flag saying whether the topological term
            was defined at all) are elementwise on ``[B, d]`` and are always
            reported.
    """

    def __init__(
        self,
        lambda_end: float = 1.0,
        pooling: str = "cls",
        eps_norm: float = 1e-12,
        lambda_topo: float = 0.5,
        topo_batch_size: int = 0,
        diagnostics: bool = False,
    ):
        super().__init__()
        if lambda_end < 0 or lambda_topo < 0:
            raise ValueError("lambda_end and lambda_topo must be non-negative")
        topo_batch_size = int(topo_batch_size or 0)
        if topo_batch_size < 0 or topo_batch_size == 1:
            raise ValueError(
                "topo_batch_size must be 0 (one diagram per training batch) or >= 2, "
                f"got {topo_batch_size}"
            )
        self.lambda_topo = float(lambda_topo)
        # The cloud the persistence term reads, in rows. 0 keeps the cloud the
        # optimiser's batch.
        self.topo_batch_size = topo_batch_size

        self.lambda_end = float(lambda_end)
        self.pooling = pooling
        self.eps_norm = float(eps_norm)
        # Plain attribute rather than a buffer: it is a logging switch the training
        # loop flips on a stride, and it must never travel in a state dict.
        self.diagnostics = bool(diagnostics)

    # ------------------------------------------------------------------ geometry

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """norm(.) of Eq. (9), applied row-wise."""
        return F.normalize(x, p=2, dim=-1, eps=self.eps_norm)

    @staticmethod
    def _transformer_states(
        hidden_states: Sequence[torch.Tensor],
    ) -> list[torch.Tensor]:
        """The L Transformer layers: hidden_states[0] is the embedding output."""
        states = list(hidden_states)
        if len(states) > 1:
            states = states[1:]
        return states

    def endpoint_states(
        self,
        hidden_states: Sequence[torch.Tensor],
        attention_mask: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        """``[Z^(1), Z^(L)]`` -- the only two depths anything downstream reads.

        The objective is an endpoint one: every loss term reads ``Z^(L)`` and
        nothing else, and ``Z^(1)`` exists only for the ``cos_first`` diagnostic.
        Pooling only these two, rather than every depth, saves ten sentence-poolings
        per step on a 12-layer student -- and under mean pooling each one is a full
        ``[B, L, d]`` reduction.

        A single supervised depth returns one state, so ``states[0] is states[-1]``.
        """
        states = self._transformer_states(hidden_states)
        if not states:
            return []
        endpoints = states if len(states) == 1 else [states[0], states[-1]]
        return [
            self.normalize(_pool(state, attention_mask, self.pooling).float())
            for state in endpoints
        ]

    # ------------------------------------------------------------------ losses

    def endpoint_loss(
        self, final_state: torch.Tensor, teacher: torch.Tensor
    ) -> torch.Tensor:
        """Endpoint semantic distillation, Eq. (36)."""
        return (1.0 - (final_state * teacher).sum(dim=-1)).mean()

    def topological_loss_against_deaths(
        self, final_state: torch.Tensor, teacher_deaths: torch.Tensor
    ) -> torch.Tensor:
        """The H0 term against a teacher diagram built outside the training step.

        The teacher side of this loss is a constant, so where it is computed is a
        scheduling question, not a modelling one; see
        :func:`orbit_kd.method.topology.h0_loss_against_deaths`.
        """
        return h0_loss_against_deaths(
            final_state,
            teacher_deaths,
            metric=TOPO_METRIC,
            chunk_size=self.topo_batch_size,
        )

    def topological_loss(
        self, final_state: torch.Tensor, teacher: torch.Tensor
    ) -> torch.Tensor:
        """H0 persistence matching between the two batches.

        Both diagrams are read off the batch's minimum spanning tree, so this is a
        statement about the connectivity of the point cloud and nothing else: it
        needs no correspondence between the two spaces' axes and no equality of
        their dimensions, which is why ``teacher`` here may be the *unprojected*
        teacher cache. The teacher side is a constant (no_grad inside).
        """
        return h0_topological_loss(
            final_state,
            teacher,
            metric=TOPO_METRIC,
            chunk_size=self.topo_batch_size,
        )

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        hidden_states: Iterable[torch.Tensor],
        teacher: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        teacher_topo: torch.Tensor | None = None,
        teacher_deaths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute L_total of Eq. (38).

        Args:
            hidden_states: the student's per-layer token states, as returned by
                ``output_hidden_states=True`` (embedding output first).
            teacher: cached teacher targets already mapped by ``P_T`` and normalised,
                ``[B, d_S]``.
            attention_mask: student attention mask, needed for mean pooling.
            teacher_topo: optional cached teacher embeddings in the teacher's *own*
                dimension ``[B, d_T]``, read by the topological term. ``None`` falls
                back to the projected targets.
            teacher_deaths: the same H0 term's teacher side, already reduced to its
                ``[B - 1]`` sorted death times by the collate. It supersedes
                ``teacher_topo`` when given -- it is what ``teacher_topo`` would have
                been turned into here, computed off the training step's critical path.
        """
        hidden_states = list(hidden_states)
        states = self.endpoint_states(hidden_states, attention_mask)
        if not states:
            raise ValueError("hidden_states contained no supervised layer")
        # The node every term of the objective passes through on its way into the
        # encoder. Reading the per-term gradients here puts them on one scale.
        grad_node = hidden_states[-1]

        teacher = teacher.to(states[-1].dtype)
        teacher = self.normalize(teacher)
        student_view = states[-1]
        if teacher.shape != student_view.shape:
            raise ValueError(
                f"teacher targets have shape {tuple(teacher.shape)} but the student's "
                f"final state has shape {tuple(student_view.shape)}; teacher embeddings "
                "must be projected into the student dimension before training"
            )

        loss_end = self.endpoint_loss(student_view, teacher)

        # ``teacher_topo`` is the teacher cache in its *own* d_T; falling back to the
        # projected target would supervise the run through P_T twice over. Both
        # halves of L_topo read the same cloud.
        topo_target = teacher if teacher_topo is None else teacher_topo.float()
        zero = torch.zeros((), device=teacher.device, dtype=teacher.dtype)

        # A single-sample tail batch has no MST, so the term is simply absent there.
        # A zero in the log is otherwise three different things -- the weight is 0,
        # the batch was too small, or the two diagrams already agree -- so the term
        # reports whether it was defined at all next to its value.
        # How many rows each diagram is actually built on: the whole batch, or the
        # chunk ``topo_batch_size`` asked for. ``chunk_count`` falls back to the batch
        # when the batch is the smaller of the two (an epoch's tail batch), so this is
        # the size that decides whether a diagram exists at all.
        topo_rows = student_view.shape[0]
        chunks = chunk_count(topo_rows, self.topo_batch_size)
        if chunks > 1:
            topo_rows = self.topo_batch_size
        topo_active = self.lambda_topo > 0.0 and topo_rows >= 2
        if topo_active:
            if teacher_deaths is not None:
                loss_topo = self.topological_loss_against_deaths(
                    student_view, teacher_deaths
                )
            else:
                loss_topo = self.topological_loss(student_view, topo_target)
        else:
            loss_topo = zero

        total = self.lambda_end * loss_end + self.lambda_topo * loss_topo

        reported: dict[str, torch.Tensor | float] = {
            "loss_total": total,
            "loss_end": loss_end,
            "loss_topo": loss_topo,
            "loss_h0": loss_topo,
        }
        # Tier 1 first: the gradient readings need the graph the backward has not
        # consumed yet, and they are the one group that must run outside no_grad.
        if self.diagnostics:
            reported.update(
                self._gradient_diagnostics(
                    grad_node,
                    total=total,
                    loss_end=loss_end,
                    loss_topo=loss_topo,
                )
            )

        with torch.no_grad():
            reported.update(
                {
                    # Only the final layer is supervised; the shallow cosine is logged
                    # next to it as a free sanity check on the untouched lower stack.
                    "cos_first": (states[0] * teacher).sum(dim=-1).mean(),
                    "cos_final": (states[-1] * teacher).sum(dim=-1).mean(),
                    # What each term actually contributed to the number that was
                    # differentiated, as opposed to the term's own magnitude.
                    "w_end": self.lambda_end * loss_end,
                    "w_topo": self.lambda_topo * loss_topo,
                    "topo_active": float(topo_active),
                }
            )
            reported.update(self._shape_diagnostics(student_view, teacher, topo_target))
            reported.update(
                self._topology_diagnostics(
                    student_view,
                    topo_target,
                    teacher_deaths=teacher_deaths,
                    topo_active=topo_active,
                )
            )
            if self.diagnostics:
                mid = self._middle_state(hidden_states, attention_mask)
                if mid is not None and mid.shape == teacher.shape:
                    reported["cos_mid"] = (mid * teacher).sum(dim=-1).mean()

            metrics = scalar_metrics(**reported)

        return total, metrics

    # -------------------------------------------------------------- diagnostics

    def _gradient_diagnostics(
        self, node: torch.Tensor, *, total: torch.Tensor, **terms: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Weighted per-term gradient norms at the student's final hidden state.

        The loss *values* in the record say how large each term is; these say how
        hard each one is pulling, which is the only one of the two the optimizer
        reads. ``g_total`` is the norm of their vector sum, so the gap between it
        and the sum of the parts is how much the terms are cancelling.
        """
        if not (torch.is_grad_enabled() and node.requires_grad):
            return {}
        weights = {
            "end": self.lambda_end,
            "topo": self.lambda_topo,
            "total": 1.0,
        }
        named = {name.removeprefix("loss_"): term for name, term in terms.items()}
        named["total"] = total
        return grad_norms(node, named, weights)

    @staticmethod
    def _shape_diagnostics(
        final_state: torch.Tensor, teacher: torch.Tensor, topo_target: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Is the batch following the teacher's geometry, or folding in on itself?

        ``cos_final`` can rise either way. ``spread_*`` and ``erank_*`` say which,
        and ``gram_*`` compares the batch's cosine Gram matrix with the teacher's --
        against ``topo_target``, i.e. the teacher in its own width when the run has
        it, since the comparison is rotation- and dimension-invariant.
        """
        rmse, corr = gram_agreement(final_state, topo_target)
        return {
            "spread_student": batch_spread(final_state),
            "spread_teacher": batch_spread(teacher),
            "gram_rmse_batch": rmse,
            "gram_corr_batch": corr,
        }

    def _topology_diagnostics(
        self,
        final_state: torch.Tensor,
        topo_target: torch.Tensor,
        *,
        teacher_deaths: torch.Tensor | None,
        topo_active: bool,
    ) -> dict[str, torch.Tensor]:
        """The signed residual of L_H0.

        ``L_H0`` is a squared error, so it throws away the one directional thing it
        knows: ``death_bias = mean(d_student - d_teacher)`` is negative while the
        student's cloud is more tightly connected than the teacher's and positive
        while it is looser.
        """
        out: dict[str, torch.Tensor] = {}
        if teacher_deaths is not None:
            out["death_mean_t"] = teacher_deaths.float().mean()

        if not self.diagnostics:
            return out

        if topo_active:
            student_deaths = h0_death_times(
                final_state,
                metric=TOPO_METRIC,
                sort=True,
                chunk_size=self.topo_batch_size,
            )
            reference = (
                teacher_deaths
                if teacher_deaths is not None
                else h0_death_times(
                    topo_target,
                    metric=TOPO_METRIC,
                    sort=True,
                    chunk_size=self.topo_batch_size,
                )
            )
            reference = reference.to(student_deaths.device, student_deaths.dtype)
            out["death_mean_s"] = student_deaths.mean()
            out.setdefault("death_mean_t", reference.mean())
            if reference.shape == student_deaths.shape:
                out["death_bias"] = (student_deaths - reference).mean()

        out["erank_student"] = effective_rank(final_state)
        out["erank_teacher"] = effective_rank(topo_target)
        return out

    def _middle_state(
        self,
        hidden_states: Sequence[torch.Tensor],
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """``Z^(L/2)``, pooled and normalised, for the depth profile.

        :meth:`endpoint_states` deliberately skips every interior depth, because the
        objective reads none of them. This pools one of them back, under no_grad and
        on the diagnostic stride only: with the endpoint the only supervised state,
        where the middle of the stack sits relative to the target is the cheapest
        available reading of how far down the trajectory the endpoint term reaches.
        """
        states = self._transformer_states(hidden_states)
        if len(states) < 3:
            return None
        middle = states[len(states) // 2]
        return self.normalize(_pool(middle, attention_mask, self.pooling).float())
