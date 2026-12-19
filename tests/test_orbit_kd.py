"""Tests for ORBIT-KD.

The objective is L_end + lambda_topo * L_H0: an endpoint anchored on the frozen
teacher target (Eq. 36) and an H0 persistence term that matches the shape of each
batch to the teacher's. These tests pin that objective, the pooling that feeds it,
and the frozen map P_T = P_PCA R the targets arrive through -- the part of the recipe
that decides *where* the endpoint is, now that nothing supervises the path taken to
reach it.
"""

import pytest
import torch

from orbit_kd.method.objective import OrbitKD
from orbit_kd.utils.pooling import pool_sentence_embedding
from orbit_kd.method.projection import (
    fit_gauge_alignment,
    fit_pca_projection,
    project_teacher_embeddings,
)


def _criterion(**kwargs) -> OrbitKD:
    # Most of these tests check the arithmetic of L_end, so the H0 term the recipe
    # adds is left out unless a test asks for it.
    kwargs.setdefault("lambda_topo", 0.0)
    return OrbitKD(**kwargs)


def test_criterion_has_no_trainable_parameters():
    # The paper's claim that training adds no module and inference is unchanged rests
    # on this: the objective is analytic in the cached targets.
    assert list(_criterion().parameters()) == []


def test_forward_combines_the_two_weighted_terms():
    criterion = _criterion(lambda_end=0.7, lambda_topo=0.3)
    batch, dim, tokens, layers = 4, 8, 5, 4
    generator = torch.Generator().manual_seed(40)
    hidden_states = [
        torch.randn(batch, tokens, dim, generator=generator) for _ in range(layers + 1)
    ]
    teacher = torch.nn.functional.normalize(
        torch.randn(batch, dim, generator=generator), dim=-1
    )
    teacher_topo = torch.randn(batch, 32, generator=generator)

    total, metrics = criterion(
        hidden_states=hidden_states, teacher=teacher, teacher_topo=teacher_topo
    )

    expected = 0.7 * metrics["loss_end"] + 0.3 * metrics["loss_topo"]
    assert float(total) == pytest.approx(expected, rel=1e-5)
    assert metrics["loss_topo"] > 0.0
    # The losses and the weighted contributions that make up the total, plus the
    # tier-0 diagnostics. Everything else is behind the `diagnostics` switch.
    assert set(metrics) == {
        "loss_total",
        "loss_end",
        "loss_topo",
        "loss_h0",
        "cos_first",
        "cos_final",
        "w_end",
        "w_topo",
        "topo_active",
        "spread_student",
        "spread_teacher",
        "gram_rmse_batch",
        "gram_corr_batch",
    }
    assert metrics["w_end"] == pytest.approx(0.7 * metrics["loss_end"], rel=1e-5)
    assert metrics["w_topo"] == pytest.approx(0.3 * metrics["loss_topo"], rel=1e-5)


def test_negative_objective_weights_are_rejected():
    with pytest.raises(ValueError, match="must be non-negative"):
        OrbitKD(lambda_end=-1.0)
    with pytest.raises(ValueError, match="must be non-negative"):
        OrbitKD(lambda_topo=-1.0)


def _pool_every_depth(criterion, hidden_states, mask):
    """Every Transformer depth pooled and normalised the way the objective pools one.

    The reference the endpoint pooling is checked against: ``hidden_states[0]`` is
    the embedding output, not a Transformer layer, so it is never a supervised depth.
    """
    states = hidden_states[1:] if len(hidden_states) > 1 else hidden_states
    return [
        criterion.normalize(
            pool_sentence_embedding(state, mask, criterion.pooling).float()
        )
        for state in states
    ]


def test_embedding_layer_is_always_excluded():
    """``Z^(1)`` is the first Transformer layer: the embedding output that comes
    first in ``hidden_states`` is never read, not even by ``cos_first``."""
    criterion = _criterion()
    hidden_states = [torch.randn(4, 5, 8) for _ in range(7)]

    endpoints = criterion.endpoint_states(hidden_states, None)

    assert torch.equal(
        endpoints[0],
        criterion.normalize(hidden_states[1][:, 0, :]),
    )
    assert torch.equal(
        endpoints[-1],
        criterion.normalize(hidden_states[-1][:, 0, :]),
    )


def test_endpoint_states_are_normalised_and_respect_the_mask():
    criterion = _criterion(pooling="mean")
    hidden_states = [torch.randn(3, 4, 8) for _ in range(3)]
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]])

    states = criterion.endpoint_states(hidden_states, mask)

    assert all(torch.allclose(z.norm(dim=-1), torch.ones(3), atol=1e-5) for z in states)
    padded = hidden_states[-1][2, 0, :]
    assert torch.allclose(
        states[-1][2], torch.nn.functional.normalize(padded, dim=-1), atol=1e-5
    )


def test_teacher_dimension_mismatch_is_rejected():
    criterion = _criterion()
    hidden_states = [torch.randn(4, 5, 8) for _ in range(3)]

    with pytest.raises(ValueError, match="projected into the student dimension"):
        criterion(hidden_states=hidden_states, teacher=torch.randn(4, 16))


def test_pca_projection_maps_onto_the_student_sphere():
    generator = torch.Generator().manual_seed(50)
    embeddings = torch.randn(64, 32, generator=generator)

    projection, mean = fit_pca_projection(embeddings, out_dim=8)
    targets = project_teacher_embeddings(embeddings, projection)

    assert projection.shape == (32, 8)
    assert mean.shape == (32,)
    # Orthonormal columns: the map is a rotation onto the leading subspace.
    assert torch.allclose(projection.T @ projection, torch.eye(8), atol=1e-5)
    assert targets.shape == (64, 8)
    assert torch.allclose(targets.norm(dim=-1), torch.ones(64), atol=1e-5)


def test_pca_projection_is_the_identity_when_dimensions_match():
    embeddings = torch.randn(16, 8)

    projection, _ = fit_pca_projection(embeddings, out_dim=8)

    assert torch.allclose(projection, torch.eye(8))


def test_pca_projection_keeps_the_dominant_directions():
    generator = torch.Generator().manual_seed(51)
    latent = torch.randn(200, 2, generator=generator)
    basis = torch.zeros(2, 6)
    basis[0, 0] = 10.0
    basis[1, 1] = 5.0
    embeddings = latent @ basis + 1e-3 * torch.randn(200, 6, generator=generator)

    projection, _ = fit_pca_projection(embeddings, out_dim=2)

    # The two retained directions have to span the plane the data actually lives in.
    plane = torch.eye(6)[:, :2]
    residual = projection - plane @ (plane.T @ projection)
    assert float(residual.abs().max()) < 1e-2


def test_pca_projection_completes_an_undersized_corpus():
    """A debug-sized corpus spans too few directions; the map must still be valid."""
    generator = torch.Generator().manual_seed(52)
    embeddings = torch.randn(4, 32, generator=generator)

    projection, _ = fit_pca_projection(embeddings, out_dim=8)
    targets = project_teacher_embeddings(embeddings, projection)

    assert projection.shape == (32, 8)
    assert torch.allclose(projection.T @ projection, torch.eye(8), atol=1e-5)
    assert torch.allclose(targets.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_pca_projection_rejects_a_non_positive_dimension():
    with pytest.raises(ValueError, match="out_dim must be positive"):
        fit_pca_projection(torch.randn(16, 32), out_dim=0)


def test_gauge_alignment_recovers_a_hidden_rotation():
    """If the student is the target seen through an unknown rotation, Procrustes
    finds that rotation and the aligned targets coincide with the student."""
    generator = torch.Generator().manual_seed(300)
    targets = torch.nn.functional.normalize(
        torch.randn(400, 16, generator=generator), dim=-1
    )
    hidden, _ = torch.linalg.qr(torch.randn(16, 16, generator=generator))
    student = targets @ hidden

    rotation, stats = fit_gauge_alignment(targets, student)

    assert torch.allclose(rotation @ rotation.T, torch.eye(16), atol=1e-5)
    assert torch.allclose(targets @ rotation, student, atol=1e-5)
    assert stats["cos_after"] == pytest.approx(1.0, abs=1e-5)
    assert stats["cos_after"] > stats["cos_before"]


def test_gauge_alignment_leaves_the_relational_geometry_unchanged():
    """R rotates inside the PCA subspace: the Gram matrix, and therefore the
    relational geometry and the retained variance, are exactly what they were."""
    generator = torch.Generator().manual_seed(310)
    targets = torch.nn.functional.normalize(
        torch.randn(300, 12, generator=generator), dim=-1
    )
    student = torch.nn.functional.normalize(
        torch.randn(300, 12, generator=generator), dim=-1
    )

    rotation, _ = fit_gauge_alignment(targets, student)
    aligned = targets @ rotation

    assert torch.allclose(aligned @ aligned.T, targets @ targets.T, atol=1e-5)
    assert torch.allclose(aligned.norm(dim=-1), torch.ones(300), atol=1e-5)


def test_gauge_alignment_rejects_mismatched_inputs():
    with pytest.raises(ValueError):
        fit_gauge_alignment(torch.randn(10, 4), torch.randn(9, 4))


def test_gauge_refit_never_lowers_the_cosine_of_the_current_student():
    """Alternating step: for a fixed student, the refit R is the exact minimiser over
    O(d), so the cosine under the refit gauge is at least the cosine under any
    earlier gauge (here: the one fitted to a different, earlier student)."""
    generator = torch.Generator().manual_seed(320)
    targets = torch.nn.functional.normalize(
        torch.randn(500, 16, generator=generator), dim=-1
    )
    student_initial = torch.nn.functional.normalize(
        targets + 0.8 * torch.randn(500, 16, generator=generator), dim=-1
    )
    rotation_initial, _ = fit_gauge_alignment(targets, student_initial)
    drift, _ = torch.linalg.qr(torch.randn(16, 16, generator=generator))
    student_later = torch.nn.functional.normalize(
        (targets @ rotation_initial @ drift)
        + 0.3 * torch.randn(500, 16, generator=generator),
        dim=-1,
    )

    under_old_gauge = float(
        ((targets @ rotation_initial) * student_later).sum(dim=-1).mean()
    )
    _, stats = fit_gauge_alignment(targets, student_later)

    assert stats["cos_after"] >= under_old_gauge - 1e-6
    assert (
        stats["cos_after"] > under_old_gauge + 0.1
    )  # the drift was large, so the refit must matter


def test_the_supervised_depth_is_the_last_layer_alone():
    """Moving the shallow depth shifts what ``cos_first`` reports, but only the final
    layer carries loss -- under the full recipe, H0 term included -- so it cannot
    move the objective."""
    generator = torch.Generator().manual_seed(400)
    hidden = [torch.randn(8, 5, 16, generator=generator) for _ in range(7)]
    teacher = torch.nn.functional.normalize(
        torch.randn(8, 16, generator=generator), dim=-1
    )
    shifted_hidden = list(hidden)
    shifted_hidden[1] = torch.randn(8, 5, 16, generator=generator)

    reference, base_metrics = OrbitKD()(hidden_states=hidden, teacher=teacher)
    shifted, shifted_metrics = OrbitKD()(hidden_states=shifted_hidden, teacher=teacher)

    assert float(shifted) == float(reference)
    assert shifted_metrics["cos_first"] != base_metrics["cos_first"]
    assert shifted_metrics["cos_final"] == base_metrics["cos_final"]


def test_both_active_weights_move_the_objective():
    """The other half of the claim: the test above passes because the shallow depth
    is unsupervised, not because the harness cannot see a change."""
    generator = torch.Generator().manual_seed(401)
    hidden = [torch.randn(8, 5, 16, generator=generator) for _ in range(7)]
    teacher = torch.nn.functional.normalize(
        torch.randn(8, 16, generator=generator), dim=-1
    )

    def total(**overrides):
        loss, _ = OrbitKD(**overrides)(hidden_states=hidden, teacher=teacher)
        return float(loss)

    reference = total(lambda_topo=0.5)
    assert total(lambda_topo=0.0) != reference
    assert total(lambda_topo=0.5, lambda_end=0.0) != reference


def test_endpoint_loss_is_one_minus_the_cosine_of_the_normalised_pair():
    """Eq. (36): both sides are read on the unit sphere, so neither a raw student
    state nor an unnormalised target changes the scale of the term."""
    criterion = _criterion(lambda_end=1.0)
    batch, dim, tokens = 3, 6, 4
    generator = torch.Generator().manual_seed(8)
    hidden_states = [
        torch.randn(batch, tokens, dim, generator=generator) for _ in range(3)
    ]
    teacher = torch.randn(batch, dim, generator=generator)
    total, _ = criterion(hidden_states=hidden_states, teacher=teacher)
    unit_final = torch.nn.functional.normalize(hidden_states[-1][:, 0, :], dim=-1)
    unit_teacher = torch.nn.functional.normalize(teacher, dim=-1)
    assert float(total) == pytest.approx(
        float((1 - (unit_final * unit_teacher).sum(-1)).mean()), rel=1e-5
    )


# --------------------------------------------------------------------------- #
# Reading only the depths the objective uses, and the diagram built elsewhere
# --------------------------------------------------------------------------- #


def _hidden_stack(
    layers: int, batch: int = 4, tokens: int = 5, dim: int = 8, seed: int = 5
):
    generator = torch.Generator().manual_seed(seed)
    return [
        torch.randn(batch, tokens, dim, generator=generator) for _ in range(layers + 1)
    ]


@pytest.mark.parametrize("layers", [1, 2, 6, 12])
@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_endpoint_states_are_the_two_ends_of_every_depth(layers, pooling):
    """Every loss term reads Z^(L) and cos_first reads Z^(1); the L-2 depths in
    between would be pooled and normalised only to be dropped, so they are not."""
    criterion = _criterion(pooling=pooling)
    hidden_states = _hidden_stack(layers)
    mask = torch.ones(4, 5, dtype=torch.long)
    mask[1, 3:] = 0

    full = _pool_every_depth(criterion, hidden_states, mask)
    endpoints = criterion.endpoint_states(hidden_states, mask)

    assert torch.equal(endpoints[0], full[0])
    assert torch.equal(endpoints[-1], full[-1])
    assert len(endpoints) == (1 if len(full) == 1 else 2)


def test_endpoint_states_on_a_single_depth_is_one_state():
    """With one supervised depth ``states[0]`` and ``states[-1]`` are the same
    state, so ``cos_first`` and ``cos_final`` read one vector."""
    criterion = _criterion()
    endpoints = criterion.endpoint_states([torch.randn(3, 4, 8)], None)

    assert len(endpoints) == 1
    assert endpoints[0] is endpoints[-1]


def test_the_forward_reads_the_shallow_depth_for_cos_first():
    """cos_first has to keep meaning the first supervised depth, not the last."""
    criterion = _criterion()
    hidden_states = _hidden_stack(6)
    teacher = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)

    _, metrics = criterion(hidden_states=hidden_states, teacher=teacher)
    states = _pool_every_depth(criterion, hidden_states, None)
    normalised_teacher = criterion.normalize(teacher)

    assert metrics["cos_first"] == pytest.approx(
        float((states[0] * normalised_teacher).sum(dim=-1).mean()), abs=1e-6
    )
    assert metrics["cos_final"] == pytest.approx(
        float((states[-1] * normalised_teacher).sum(dim=-1).mean()), abs=1e-6
    )
    assert metrics["cos_first"] != pytest.approx(metrics["cos_final"], abs=1e-6)


def test_a_precomputed_teacher_diagram_matches_computing_it_in_the_step():
    """The H0 term's teacher side is a constant read from a frozen cache, so the
    collate may build it in a worker instead of the GPU building it mid-step."""
    from orbit_kd.method.topology import h0_death_times

    criterion = _criterion(lambda_end=1.0, lambda_topo=0.5)
    hidden_states = _hidden_stack(4)
    teacher = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    teacher_topo = torch.randn(4, 32)

    in_step, in_step_metrics = criterion(
        hidden_states=hidden_states, teacher=teacher, teacher_topo=teacher_topo
    )
    with torch.no_grad():
        deaths = h0_death_times(teacher_topo, metric="chord", sort=True)
    precomputed, precomputed_metrics = criterion(
        hidden_states=hidden_states, teacher=teacher, teacher_deaths=deaths
    )

    assert float(in_step) == pytest.approx(float(precomputed), abs=1e-7)
    assert in_step_metrics["loss_topo"] == pytest.approx(
        precomputed_metrics["loss_topo"], abs=1e-7
    )
    assert precomputed_metrics["loss_topo"] > 0.0


def test_a_precomputed_diagram_wins_over_the_raw_cache():
    """Given both, the reduced one is what the raw one would have been reduced to,
    so it is read and the raw copy is ignored rather than recomputed."""
    from orbit_kd.method.topology import h0_death_times

    criterion = _criterion(lambda_end=0.0, lambda_topo=1.0)
    hidden_states = _hidden_stack(4)
    teacher = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    topo = torch.randn(4, 32)

    _, metrics = criterion(
        hidden_states=hidden_states,
        teacher=teacher,
        teacher_topo=torch.zeros(4, 32),  # would give a different diagram
        teacher_deaths=h0_death_times(topo, metric="chord", sort=True),
    )
    _, reference = criterion(
        hidden_states=hidden_states, teacher=teacher, teacher_topo=topo
    )

    assert metrics["loss_topo"] == pytest.approx(reference["loss_topo"], abs=1e-7)


# --------------------------------------------------------------------------- #
# Diagnostics
#
# Instrumentation, not objective: these pin that the extra numbers say what their
# names claim and -- the property the whole design rests on -- that switching them
# on changes neither the loss nor the gradient a seeded step takes.
# --------------------------------------------------------------------------- #


def _diag_batch(
    batch: int = 6, dim: int = 8, tokens: int = 5, layers: int = 4, seed: int = 7
):
    generator = torch.Generator().manual_seed(seed)
    hidden_states = [
        torch.randn(batch, tokens, dim, generator=generator, requires_grad=True)
        for _ in range(layers + 1)
    ]
    teacher = torch.nn.functional.normalize(
        torch.randn(batch, dim, generator=generator), dim=-1
    )
    teacher_topo = torch.randn(batch, 32, generator=generator)
    return hidden_states, teacher, teacher_topo


def test_diagnostics_do_not_change_the_loss_or_the_gradient():
    hidden_states, teacher, teacher_topo = _diag_batch()
    criterion = _criterion(lambda_end=1.0, lambda_topo=0.1)

    plain, _ = criterion(
        hidden_states=hidden_states, teacher=teacher, teacher_topo=teacher_topo
    )
    plain.backward()
    without = hidden_states[-1].grad.clone()

    hidden_states[-1].grad = None
    criterion.diagnostics = True
    instrumented, metrics = criterion(
        hidden_states=hidden_states, teacher=teacher, teacher_topo=teacher_topo
    )
    instrumented.backward()

    assert float(instrumented) == pytest.approx(float(plain), rel=1e-6)
    assert torch.allclose(hidden_states[-1].grad, without, atol=1e-6)
    assert metrics["g_total"] == pytest.approx(float(without.norm()), rel=1e-5)


def test_grad_norms_carry_the_weight_each_term_enters_with():
    """A term reported large but entering at a small weight must read small."""
    hidden_states, teacher, teacher_topo = _diag_batch()
    loud = _criterion(lambda_end=1.0, lambda_topo=1.0, diagnostics=True)
    quiet = _criterion(lambda_end=1.0, lambda_topo=0.01, diagnostics=True)

    _, loud_metrics = loud(
        hidden_states=hidden_states, teacher=teacher, teacher_topo=teacher_topo
    )
    _, quiet_metrics = quiet(
        hidden_states=hidden_states, teacher=teacher, teacher_topo=teacher_topo
    )

    # Same term, same batch, a hundredth of the weight: a hundredth of the pull.
    assert loud_metrics["g_topo"] > 0.0
    assert quiet_metrics["g_topo"] == pytest.approx(
        0.01 * loud_metrics["g_topo"], rel=1e-4
    )
    # ... while the reported term value is unchanged, which is the whole point.
    assert quiet_metrics["loss_topo"] == pytest.approx(
        loud_metrics["loss_topo"], rel=1e-6
    )


def test_a_disabled_term_reports_zero_pull_rather_than_no_key():
    hidden_states, teacher, teacher_topo = _diag_batch()
    criterion = _criterion(lambda_end=1.0, lambda_topo=0.0, diagnostics=True)

    _, metrics = criterion(
        hidden_states=hidden_states, teacher=teacher, teacher_topo=teacher_topo
    )

    assert metrics["g_topo"] == 0.0
    assert metrics["g_end"] > 0.0


def test_active_flags_separate_a_disabled_term_from_a_satisfied_one():
    """`loss_topo == 0` is three different results; the flags say which."""
    hidden_states, teacher, _ = _diag_batch(batch=6)

    off = _criterion(lambda_topo=0.0)
    _, metrics = off(hidden_states=hidden_states, teacher=teacher)
    assert metrics["topo_active"] == 0.0

    on = _criterion(lambda_topo=1.0)
    _, metrics = on(
        hidden_states=hidden_states, teacher=teacher, teacher_topo=torch.randn(6, 32)
    )
    assert metrics["topo_active"] == 1.0

    # A batch of one has no minimum spanning tree, so the term is not defined even
    # though the weight is on.
    tail, tail_teacher, _ = _diag_batch(batch=1)
    _, metrics = on(
        hidden_states=tail, teacher=tail_teacher, teacher_topo=torch.randn(1, 32)
    )
    assert metrics["topo_active"] == 0.0


def test_death_bias_signs_a_student_that_is_too_tightly_connected():
    """L_H0 is a squared error; the bias keeps the direction it throws away."""
    from orbit_kd.method.topology import h0_death_times

    hidden_states, teacher, _ = _diag_batch(batch=6)
    criterion = _criterion(lambda_topo=1.0, diagnostics=True)
    # A teacher cloud deliberately more spread out than anything the student's
    # untrained final layer produces: its merge tree has the longer edges.
    spread = torch.nn.functional.normalize(torch.eye(6, 32), dim=-1)

    _, metrics = criterion(
        hidden_states=hidden_states,
        teacher=teacher,
        teacher_deaths=h0_death_times(spread, metric="chord", sort=True),
    )

    assert metrics["death_bias"] == pytest.approx(
        metrics["death_mean_s"] - metrics["death_mean_t"], abs=1e-6
    )
    assert metrics["death_bias"] < 0.0


def test_spread_falls_as_the_batch_collapses_while_the_cosine_does_not():
    """The reading `cos_final` alone cannot give: a folded batch on target."""
    batch, dim, tokens = 6, 8, 5
    teacher = torch.nn.functional.normalize(torch.randn(batch, dim), dim=-1)
    collapsed = teacher[:1].expand(batch, dim).clone()
    hidden_states = [torch.zeros(batch, tokens, dim) for _ in range(3)]
    hidden_states[-1][:, 0, :] = collapsed

    criterion = _criterion()
    _, metrics = criterion(hidden_states=hidden_states, teacher=collapsed)

    assert metrics["cos_final"] == pytest.approx(1.0, abs=1e-5)
    assert metrics["spread_student"] == pytest.approx(0.0, abs=1e-5)
