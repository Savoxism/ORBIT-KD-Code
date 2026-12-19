"""The frozen target map ``P_T = P_PCA R``: the PCA subspace, the Procrustes gauge,
and how a run fits, records and refits them."""

import pytest
import torch
from stubs import build_stub_trainer

from orbit_kd.method.projection import (
    calibration_index,
    fit_gauge_alignment,
    fit_pca_projection,
    project_teacher_embeddings,
    retained_energy,
    rotation_change,
)
from orbit_kd.method.target_map import TargetMap


def _spectral_data(rows: int = 400, dim: int = 32, seed: int = 0) -> torch.Tensor:
    """Embeddings with a hard spectral gap: all the energy is in two directions."""
    generator = torch.Generator().manual_seed(seed)
    latent = torch.randn(rows, 2, generator=generator)
    basis = torch.zeros(2, dim)
    basis[0, 0] = 10.0
    basis[1, 1] = 6.0
    return latent @ basis + 1e-2 * torch.randn(rows, dim, generator=generator)


def test_pca_keeps_the_spectral_subspace():
    embeddings = _spectral_data()
    projection, mean = fit_pca_projection(embeddings, out_dim=6)

    assert projection.shape == (32, 6)
    assert torch.allclose(projection.T @ projection, torch.eye(6), atol=1e-5)
    assert torch.allclose(mean, embeddings.mean(dim=0))
    # All the energy is in two directions, and PCA finds both.
    assert retained_energy(embeddings, projection) > 0.99


def test_a_wide_student_gets_the_identity_map():
    embeddings = _spectral_data(dim=8)
    projection, _ = fit_pca_projection(embeddings, out_dim=12)

    assert torch.equal(projection, torch.eye(8))


def test_retained_energy_agrees_with_the_direct_ratio_for_isometries():
    embeddings = _spectral_data()
    projection, _ = fit_pca_projection(embeddings, out_dim=6)

    direct = float((embeddings @ projection).pow(2).sum() / embeddings.pow(2).sum())
    assert retained_energy(embeddings, projection) == pytest.approx(direct, abs=1e-5)


def test_projected_targets_are_unit_vectors():
    embeddings = _spectral_data()
    projection, _ = fit_pca_projection(embeddings, out_dim=6)
    targets = project_teacher_embeddings(embeddings, projection)

    assert torch.allclose(targets.norm(dim=-1), torch.ones(len(targets)), atol=1e-5)


def test_calibration_index_is_evenly_spaced_and_deterministic():
    index = calibration_index(100, 10)

    assert len(index) == 10
    assert index[0] == 0 and index[-1] == 99
    assert torch.equal(index, calibration_index(100, 10))
    assert len(calibration_index(100, 0)) == 100
    with pytest.raises(ValueError):
        calibration_index(100, 1)


def test_procrustes_gauge_is_orthogonal_and_raises_the_cosine():
    generator = torch.Generator().manual_seed(17)
    targets = torch.nn.functional.normalize(
        torch.randn(300, 12, generator=generator), dim=-1
    )
    rotation_true, _ = torch.linalg.qr(torch.randn(12, 12, generator=generator))
    student = torch.nn.functional.normalize(
        targets @ rotation_true + 0.1 * torch.randn(300, 12, generator=generator),
        dim=-1,
    )

    rotation, stats = fit_gauge_alignment(targets, student)

    assert torch.allclose(rotation.T @ rotation, torch.eye(12), atol=1e-5)
    assert stats["cos_after"] > stats["cos_before"]
    assert stats["cos_after"] > 0.9


def test_participation_ratio_detects_a_rank_one_cross_covariance():
    """PR is the diagnostic that predicts a null gauge ablation in advance: at PR ~ 1
    the rotation can only map one mean vector onto another."""
    generator = torch.Generator().manual_seed(18)
    direction_t = torch.nn.functional.normalize(
        torch.randn(16, generator=generator), dim=0
    )
    direction_z = torch.nn.functional.normalize(
        torch.randn(16, generator=generator), dim=0
    )
    # Both clouds sit almost on top of one direction: the cross-covariance is rank one.
    targets = torch.nn.functional.normalize(
        direction_t + 0.02 * torch.randn(600, 16, generator=generator), dim=-1
    )
    student = torch.nn.functional.normalize(
        direction_z + 0.02 * torch.randn(600, 16, generator=generator), dim=-1
    )

    _, degenerate = fit_gauge_alignment(targets, student)
    _, isotropic = fit_gauge_alignment(
        torch.nn.functional.normalize(
            torch.randn(600, 16, generator=generator), dim=-1
        ),
        torch.nn.functional.normalize(
            torch.randn(600, 16, generator=generator), dim=-1
        ),
    )

    assert degenerate["participation_ratio"] < 1.2
    assert degenerate["top_singular_share"] > 0.9
    assert isotropic["participation_ratio"] > 5.0


def test_rotation_change_is_zero_for_an_unchanged_gauge():
    rotation, _ = torch.linalg.qr(torch.randn(8, 8))

    change = rotation_change(rotation, rotation)

    assert change["rotation_mean_angle_deg"] == pytest.approx(0.0, abs=1e-3)
    assert change["rotation_max_angle_deg"] == pytest.approx(0.0, abs=1e-3)


# --------------------------------------------------------------------------- #
# Wiring: the run fits the map once, records it, and refits only the gauge
# --------------------------------------------------------------------------- #


def _fit(student_init, *, rows=64, gauge_align=True, gauge_align_samples=None):
    teacher = _spectral_data(rows=rows, dim=32, seed=19)
    texts = [f"sentence {i}" for i in range(rows)]
    return TargetMap.fit(
        teacher,
        texts,
        student_dim=student_init.shape[1],
        embed_student=lambda batch: student_init[: len(batch)],
        gauge_align=gauge_align,
        gauge_align_samples=rows if gauge_align_samples is None else gauge_align_samples,
    )


def _targets_for(**overrides):
    student_dim, rows = 8, 64
    generator = torch.Generator().manual_seed(19)
    student_init = torch.nn.functional.normalize(
        torch.randn(rows, student_dim, generator=generator), dim=-1
    )
    return _fit(student_init, rows=rows, **overrides)[1]


def test_the_gauge_leaves_the_target_geometry_alone():
    aligned = _targets_for(gauge_align=True)
    unaligned = _targets_for(gauge_align=False)

    assert not torch.allclose(aligned, unaligned)
    assert torch.allclose(aligned @ aligned.T, unaligned @ unaligned.T, atol=1e-5)


def test_without_the_gauge_there_is_nothing_to_refit():
    generator = torch.Generator().manual_seed(21)
    student_init = torch.nn.functional.normalize(
        torch.randn(64, 8, generator=generator), dim=-1
    )
    target_map, targets = _fit(student_init, gauge_align=False)
    before = targets.clone()

    assert not target_map.gauge_aligned
    assert target_map.refit(targets, lambda batch: 1 / 0, epoch=0) is None
    assert torch.equal(targets, before)


def test_the_gauge_subset_is_selected_once_and_saved(tmp_path):
    """The run writes the fitted map at setup, with its fixed calibration subset."""
    trainer = build_stub_trainer(
        tmp_path, gauge_align=True, gauge_align_samples=16, gauge_refit_every=1
    )

    saved = torch.load(tmp_path / "ckpt" / "teacher_projection.pt", map_location="cpu")
    indices = saved["gauge_fit_indices"]

    assert len(indices) == 16
    assert len(indices.unique()) == 16
    assert torch.equal(indices, trainer.target_map.calibration)
    assert saved["gauge_refit_every"] == 1
    assert saved["teacher_model"] == trainer.config.teacher_model
    assert saved["gauge_subset_policy"] == "fixed_evenly_spaced"
    assert len(saved["gauge_history"]) == 1
    assert torch.equal(saved["gauge_matrix"], saved["gauge_matrix_initial"])

    # After an epoch the student has moved, so a refit turns the frame: it rewrites
    # the targets in place, and the saved map with them.
    trainer.train_epoch(0)
    before = trainer.targets.clone()
    stats = trainer.refit_gauge(0)
    saved = torch.load(tmp_path / "ckpt" / "teacher_projection.pt", map_location="cpu")

    assert stats["epoch"] == 1
    assert len(saved["gauge_history"]) == 2
    assert torch.equal(saved["gauge_matrix"], trainer.target_map.rotation)
    assert torch.equal(saved["gauge_matrix_initial"], trainer.target_map.initial_rotation)
    assert torch.equal(saved["gauge_fit_indices"], indices)
    assert not torch.equal(trainer.targets, before)
    # R is orthogonal: the refit moves the frame, never the geometry.
    assert torch.allclose(
        trainer.targets @ trainer.targets.T, before @ before.T, atol=1e-5
    )


def test_epoch_refits_reuse_the_initial_calibration_subset():
    rows, student_dim, fit_samples = 32, 8, 7
    teacher = _spectral_data(rows=rows, dim=24, seed=23)
    generator = torch.Generator().manual_seed(23)
    student_states = [
        torch.nn.functional.normalize(
            torch.randn(fit_samples, student_dim, generator=generator), dim=-1
        )
        for _ in range(3)
    ]
    calls = []

    def encode(texts):
        calls.append(tuple(texts))
        return student_states[len(calls) - 1]

    texts = [f"sentence {i}" for i in range(rows)]
    target_map, targets = TargetMap.fit(
        teacher,
        texts,
        student_dim=student_dim,
        embed_student=encode,
        gauge_align=True,
        gauge_align_samples=fit_samples,
    )

    target_map.refit(targets, encode, epoch=0)
    target_map.refit(targets, encode, epoch=1)

    assert len(calls) == 3
    assert calls[0] == calls[1] == calls[2]
    assert len(calls[0]) == fit_samples
    assert len(target_map.history) == 3
    assert [stats.get("epoch") for stats in target_map.history] == [None, 1, 2]
