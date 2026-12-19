"""Command line: ``orbit-kd <command>`` (or ``python -m orbit_kd <command>``).

    train     train a student with ORBIT-KD
    cache     build the teacher cache for a corpus and exit
    evaluate  score a trained student on the benchmarks
    export    turn a training checkpoint into a transformers / sentence-transformers
              model directory

For train and cache, every :class:`~orbit_kd.config.OrbitConfig` field is a flag
of the same name; a flag left out keeps the config's default, the paper's recipe.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
import types
import typing

from orbit_kd.config import OrbitConfig

log = logging.getLogger("orbit_kd")


def _field_type(field: dataclasses.Field, cls: type = OrbitConfig) -> type:
    """The scalar type of a config field (``str | None`` -> ``str``)."""
    hint = typing.get_type_hints(cls)[field.name]
    if isinstance(hint, types.UnionType) or typing.get_origin(hint) is typing.Union:
        hint = next(arg for arg in typing.get_args(hint) if arg is not type(None))
    return hint


def add_config_arguments(parser: argparse.ArgumentParser, cls: type = OrbitConfig) -> None:
    """One flag per config field, defaulting to None (= keep the config default)."""
    for field in dataclasses.fields(cls):
        kind = _field_type(field, cls)
        help_text = f"{field.metadata.get('help', '')} (default: {field.default})"
        if kind is bool:
            parser.add_argument(
                f"--{field.name}",
                action=argparse.BooleanOptionalAction,
                default=None,
                help=help_text,
            )
        else:
            parser.add_argument(
                f"--{field.name}",
                type=kind,
                default=None,
                choices=field.metadata.get("choices"),
                help=help_text,
            )


def config_from_args(args: argparse.Namespace, cls: type = OrbitConfig):
    """The config the flags describe; raises ValueError on an invalid setting."""
    names = {field.name for field in dataclasses.fields(cls)}
    return cls(
        **{
            name: value
            for name, value in vars(args).items()
            if name in names and value is not None
        }
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbit-kd",
        description="ORBIT-KD: embedding distillation through a frozen spectral interface",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train a student with ORBIT-KD")
    add_config_arguments(train)
    cache = commands.add_parser(
        "cache",
        help="build the teacher cache and exit (warm a shared --cache_dir once "
        "before starting parallel runs; --teacher_backend vllm builds it with vLLM)",
    )
    add_config_arguments(cache)

    evaluate = commands.add_parser(
        "evaluate", help="score a trained student (checkpoint or exported directory)"
    )
    evaluate.add_argument("model", help="checkpoint_epoch_<n>.pt or an exported student directory")
    evaluate.add_argument("--data_dir", default="data", help="root of the evaluation benchmarks")
    evaluate.add_argument(
        "--heldout_eval",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="select the pair thresholds on validation, then score test",
    )
    evaluate.add_argument("--output", help="write the results to this JSON file")

    export = commands.add_parser(
        "export", help="export a checkpoint as a transformers / sentence-transformers model"
    )
    export.add_argument("checkpoint", help="checkpoint_epoch_<n>.pt")
    export.add_argument("output_dir", help="directory to write the model to")
    return parser


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)


def run_train(config: OrbitConfig, *, cache_only: bool = False) -> None:
    # Imported here so `orbit-kd --help` does not load the training stack.
    from orbit_kd.training.trainer import build_trainer

    log.info("Settings:\n" + "\n".join(f"  {k:24s} {v}" for k, v in config.to_dict().items()))
    trainer = build_trainer(config)
    try:
        if cache_only:
            log.info("Teacher cache is ready; not training (orbit-kd cache)")
            return
        trainer.train()
    except KeyboardInterrupt:
        # Re-raised so the process exits non-zero: an interrupted run must not look
        # finished to whatever launched it.
        log.warning("Training interrupted")
        raise
    finally:
        trainer.close()


def run_evaluate(args: argparse.Namespace) -> dict:
    import json

    import torch

    from orbit_kd.evaluation import Evaluator
    from orbit_kd.models.export import load_student

    # Check the data before loading the model: a missing benchmark is a setup error.
    Evaluator(args.data_dir, pooling="cls", heldout=args.heldout_eval).check_data()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, pooling = load_student(args.model, device)
    evaluator = Evaluator(args.data_dir, pooling=pooling, heldout=args.heldout_eval)
    evaluator.ensure_pair_thresholds(model, tokenizer)
    results = evaluator.evaluate(model, tokenizer, "test", title=f"TEST - {args.model}")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, default=float)
        log.info(f"Results written to {args.output}")
    return results


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.command == "evaluate":
        run_evaluate(args)
        return 0
    if args.command == "export":
        from orbit_kd.models.export import export_checkpoint

        export_checkpoint(args.checkpoint, args.output_dir)
        return 0
    try:
        config = config_from_args(args)
    except ValueError as error:
        log.error(str(error))
        return 2
    if args.command == "cache" and config.teacher_backend == "vllm":
        # Its own pass: no student, no evaluation data, no transformers teacher.
        from orbit_kd.data.vllm_cache import build_vllm_cache

        build_vllm_cache(config)
        return 0
    run_train(config, cache_only=args.command == "cache")
    return 0


if __name__ == "__main__":
    sys.exit(main())
