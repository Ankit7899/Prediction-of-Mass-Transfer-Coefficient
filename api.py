import joblib
import logging
import pandas as pd
from flask import Flask, request, jsonify
from model import ModelPaths

logger = logging.getLogger(__name__)

def start_api(model_file: str = "models/kla_model.joblib", host: str = "0.0.0.0", port: int = 5000):
    app = Flask(__name__)
    model_bundle = joblib.load(model_file)
    model_pipeline = model_bundle["model"]
    feature_columns = model_bundle["meta"]["feature_columns"]

    @app.route("/ping", methods=["GET"])
    def ping():
        return jsonify({"status": "ok"})

    @app.route("/predict", methods=["POST"])
    def predict():
        payload = request.get_json()
        if payload is None:
            return jsonify({"error": "JSON required"}), 400
        if isinstance(payload, dict):
            rows = [payload]
        elif isinstance(payload, list):
            rows = payload
        else:
            return jsonify({"error": "JSON object or list expected"}), 400
        df = pd.DataFrame(rows)
        missing = set(feature_columns) - set(df.columns)
        if missing:
            return jsonify({"error": "Missing columns", "missing": list(missing)}), 400
        preds = model_pipeline.predict(df[feature_columns])
        return jsonify({"predictions": preds.tolist()})

    logger.info(f"Starting API at http://{host}:{port}")
    app.run(host=host, port=port)
