"""Web interface for the hotdog classifier."""

import io
import pathlib

import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image

from .model import build_model
from .transforms import EVAL_TRANSFORM

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = SCRIPT_DIR / "hotdog_model.pth"


def create_app(model_path: pathlib.Path = DEFAULT_MODEL_PATH) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True),
    )
    model.eval()

    @app.errorhandler(413)
    def too_large(e):
        return jsonify({"error": "File too large (max 16 MB)"}), 413

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal server error"}), 500

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/predict", methods=["POST"])
    def predict():
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        try:
            img = Image.open(io.BytesIO(file.read())).convert("RGB")
        except Exception:
            return jsonify({"error": "Cannot open image"}), 400

        with torch.no_grad():
            tensor = EVAL_TRANSFORM(img).unsqueeze(0).to(device)
            prob = torch.softmax(model(tensor), dim=1)[0]

        is_hotdog = (prob[1] > prob[0]).item()
        confidence = max(prob[0], prob[1]).item()

        return jsonify({
            "label": "Hotdog" if is_hotdog else "Not Hotdog",
            "is_hotdog": is_hotdog,
            "confidence": round(confidence * 100, 1),
        })

    return app


def run_web(model_path: pathlib.Path = DEFAULT_MODEL_PATH, port: int = 5000) -> None:
    app = create_app(model_path)
    print(f"Starting web server at http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
