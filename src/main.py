"""Command line interface for the TPM paper scripts."""

import argparse
import math
import random
from pathlib import Path

from common_folders import MODEL_FOLD_BASE, ROOT, PDBBindFold

SEED = 42


def retrain_model(
    force_test: str, model_fold: str, min_positive_samples: int = 100
) -> None:
    if min_positive_samples < 1:
        raise ValueError("--min_positive_samples must be at least 1")
    ids: list[str] = []
    if force_test:
        if "," not in force_test and Path(force_test).is_file():
            force_test = Path(force_test).read_text()
        ids = [
            part.strip().lower()
            for part in force_test.replace("\n", ",").split(",")
            if part.strip()
        ]
        if not ids or any(len(code) != 4 or not code.isalnum() for code in ids):
            raise ValueError(
                "--force_test expects four-character PDB IDs or a file containing them"
            )
    else:
        for name in ("train_all.pickle", "test_all.pickle"):
            if not (ROOT / name).is_file():
                raise FileNotFoundError(
                    f"Missing {name}. Follow DATASET_CONSTRUCTION.md before retraining."
                )

    # Defer the TensorFlow imports so help and input checks run immediately.
    import numpy as np
    import tensorflow as tf

    from create_dataset import get_data
    from train_model import train_all_models

    def seed() -> None:
        random.seed(SEED)
        np.random.seed(SEED)
        tf.random.set_seed(SEED)

    if ids:
        seed()
        get_data(force_test=",".join(ids))
    seed()
    train_all_models(
        epochs=20, model_fold=model_fold, min_positive_samples=min_positive_samples
    )


def generate_maps(args: argparse.Namespace) -> None:
    if not all(map(math.isfinite, args.center)):
        raise ValueError("--center must contain finite coordinates")
    if args.threads < 1 or not all(
        math.isfinite(v) and v > 0 for v in [args.resolution, *args.range]
    ):
        raise ValueError(
            "--threads, --resolution and --range must be positive and finite"
        )

    protein = Path(args.prot_path)
    if not protein.is_absolute() and not protein.is_file():
        protein = Path(PDBBindFold) / protein
    if not protein.is_file():
        raise FileNotFoundError(
            f"Protein file not found: {protein}. Check --prot_path or TPM_PDBBIND."
        )
    weights = Path(MODEL_FOLD_BASE) / args.model_fold
    if not weights.is_dir():
        raise FileNotFoundError(
            f"Missing weights directory: {weights}. Supply trained weights or run retrain first."
        )
    map_types = None
    if args.map_types != "None":
        map_types = [name.strip() for name in args.map_types.split(",")]
        if not all(map_types):
            raise ValueError(
                "Expected comma-separated atom types, e.g. --map_types Car,O2"
            )

    from visualise import PDBPredictor

    predictor = PDBPredictor(
        model_fold=weights, resolution=args.resolution, threads=args.threads
    )
    args.map_fold.mkdir(parents=True, exist_ok=True)
    predictor.run(
        prot_file=str(protein),
        center=args.center,
        range_=args.range,
        map_fold=args.map_fold,
        map_types=map_types,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Target Preference Map predictor")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("retrain", help="Train one-vs-all classifiers")
    train.add_argument(
        "--force_test",
        default="",
        help="Rebuild the split with these PDB IDs in the test set (comma-separated IDs or file)",
    )
    train.add_argument(
        "--min_positive_samples",
        type=int,
        default=100,
        help="Minimum positive training examples per ligand atom type (default 100, minimum 1. Training also requires validation examples)",
    )
    predict = commands.add_parser("map", help="Write MRC maps from trained weights")
    for command in (train, predict):
        command.add_argument(
            "--model_fold",
            default="model_base",
            help="Subdirectory of models/ (default model_base) or absolute path",
        )
    predict.add_argument(
        "--prot_path",
        required=True,
        help="Protein PDB file, searched locally then under TPM_PDBBIND",
    )
    predict.add_argument(
        "--map_fold",
        type=Path,
        default=ROOT / "test_maps",
        help="Output directory (default test_maps/)",
    )
    predict.add_argument(
        "--center",
        nargs=3,
        type=float,
        default=[0, 0, 0],
        help="Grid center in Å (default 0 0 0)",
    )
    predict.add_argument(
        "--range",
        nargs=3,
        type=float,
        default=[8, 8, 8],
        help="Half-widths in Å (default 8 8 8)",
    )
    predict.add_argument(
        "--resolution", type=float, default=0.35, help="Grid step in Å (default 0.35)"
    )
    predict.add_argument(
        "--threads", type=int, default=32, help="Worker processes (default 32)"
    )
    predict.add_argument(
        "--map_types",
        default="None",
        help="Comma-separated atom types (default all available)",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "retrain":
            retrain_model(args.force_test, args.model_fold, args.min_positive_samples)
        else:
            generate_maps(args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
