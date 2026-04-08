"""Single-image prediction."""

import pathlib
import sys

import torch
from PIL import Image

from .model import build_model
from .transforms import EVAL_TRANSFORM


@torch.no_grad()
def predict(image_path: str, model_path: pathlib.Path) -> None:
    """Load a saved model and classify a single image as hotdog or not."""
    path = pathlib.Path(image_path)
    if not path.is_file():
        print(f"Error: File not found: {path}", file=sys.stderr)
        raise SystemExit(1)

    if not model_path.exists():
        print(
            f"Error: Model file '{model_path}' not found. Run training first:\n"
            f"  uv run neuralnet",
            file=sys.stderr,
        )
        raise SystemExit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True),
    )
    model.eval()

    try:
        img = Image.open(path).convert("RGB")
    except (OSError, Image.UnidentifiedImageError) as exc:
        print(f"Error: Cannot open image: {exc}", file=sys.stderr)
        raise SystemExit(1)

    tensor = EVAL_TRANSFORM(img).unsqueeze(0).to(device)
    prob = torch.softmax(model(tensor), dim=1)[0]
    label = "HOTDOG 🌭" if prob[1] > prob[0] else "NOT hotdog"
    confidence = max(prob[0], prob[1]).item()
    print(f"{label}  (confidence: {confidence:.1%})")
