"""Flask web server and REST API for the Symptom-to-Disease Prediction System."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml.predictor import DiseasePredictor  # noqa: E402

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

_predictor: DiseasePredictor | None = None


def get_predictor() -> DiseasePredictor:
    """Lazy-load singleton DiseasePredictor so routes stay fast and testable."""
    global _predictor
    if _predictor is None:
        _predictor = DiseasePredictor(BASE_DIR)
    return _predictor


@app.route("/", methods=["GET"])
def index() -> Any:
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def api_health() -> Any:
    pred = get_predictor()
    return jsonify(
        {
            "status": "ok",
            "diseases_count": len(pred.label_encoder.classes_),
            "symptoms_count": len(pred.feature_columns),
        }
    )


@app.route("/api/symptoms", methods=["GET"])
def api_symptoms() -> Any:
    pred = get_predictor()
    return jsonify(pred.get_symptoms_payload())


@app.route("/api/model-info", methods=["GET"])
def api_model_info() -> Any:
    pred = get_predictor()
    return jsonify(pred.model_metrics)


@app.route("/api/extract-symptoms", methods=["POST"])
def api_extract_symptoms() -> Any:
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", ""))
    pred = get_predictor()
    result = pred.extract_symptoms_from_text(text)
    return jsonify(result)


@app.route("/api/predict", methods=["POST"])
def api_predict() -> Any:
    payload = request.get_json(silent=True) or {}
    symptoms = payload.get("symptoms", [])
    if not isinstance(symptoms, list):
        symptoms = []
    text = str(payload.get("text", ""))
    try:
        top_k = int(payload.get("top_k", 5))
    except (TypeError, ValueError):
        top_k = 5

    pred = get_predictor()
    result = pred.predict(symptoms=[str(s) for s in symptoms], text=text, top_k=top_k)
    return jsonify(result)


if __name__ == "__main__":
    # Pre-warm predictor at server launch so first browser request is instant.
    p = get_predictor()
    print(
        f"MedPredict ML server ready: {len(p.label_encoder.classes_)} diseases, "
        f"{len(p.feature_columns)} symptoms on http://127.0.0.1:5000"
    )
    app.run(host="127.0.0.1", port=5000, debug=False)
