"""ORBIT-KD: distilling sentence-embedding students through a frozen spectral
interface ``P_T = P_PCA R``.

Layout::

    config.py      OrbitConfig: every setting, its default and its validation
    cli.py         orbit-kd train | cache | evaluate | export
    method/        the objective, the H0 term and the frozen target map
    data/          the training corpus and the teacher cache
    models/        loading, pooling and exporting the student and the teacher
    training/      the training loop and what a run writes
    evaluation/    benchmarks, scoring and the summary table
    utils/         seeding, devices, mixed precision, metric read-back

Training from Python::

    from orbit_kd import OrbitConfig, build_trainer

    trainer = build_trainer(OrbitConfig(train_data="data/train_set/train_100k.csv"))
    results = trainer.train()
"""

from orbit_kd.config import OrbitConfig

__version__ = "0.1.0"

# Resolved lazily, so importing the config does not load the training stack.
_LAZY = {
    "build_trainer": ("orbit_kd.training.trainer", "build_trainer"),
    "Trainer": ("orbit_kd.training.trainer", "Trainer"),
    "OrbitKD": ("orbit_kd.method.objective", "OrbitKD"),
    "TargetMap": ("orbit_kd.method.target_map", "TargetMap"),
    "Evaluator": ("orbit_kd.evaluation.evaluator", "Evaluator"),
    "load_student": ("orbit_kd.models.export", "load_student"),
}

__all__ = ["OrbitConfig", *_LAZY, "__version__"]


def __getattr__(name):
    if name in _LAZY:
        import importlib

        module, attribute = _LAZY[name]
        return getattr(importlib.import_module(module), attribute)
    raise AttributeError(f"module 'orbit_kd' has no attribute {name!r}")
