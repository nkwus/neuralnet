"""Command-line interface."""

import argparse
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = SCRIPT_DIR / "hotdog_model.pth"
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description="Hotdog / Not-Hotdog classifier")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=DEFAULT_DATA_DIR,
        help="Where to download/store the Food-101 dataset",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--model-path",
        type=pathlib.Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to save/load model weights",
    )
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        help="Path to an image to classify instead of training",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        default=False,
        help="Launch the web UI instead of training",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port for the web UI (default: 5000)",
    )
    args = parser.parse_args()

    if args.web:
        from .web import run_web

        run_web(args.model_path, args.port)
    elif args.predict:
        from .predict import predict

        predict(args.predict, args.model_path)
    else:
        if args.epochs < 1:
            parser.error("--epochs must be at least 1")
        if args.batch_size < 1:
            parser.error("--batch-size must be at least 1")
        if args.lr <= 0:
            parser.error("--lr must be positive")

        from .engine import train

        train(args.epochs, args.batch_size, args.lr, args.data_dir, args.model_path, args.seed)
