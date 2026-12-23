# flask api for flight price prediction (/health and /predict)
import math
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)

# resolve path from this file so gunicorn and direct runs both find the model
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "flight_price_model.joblib"
model = joblib.load(MODEL_PATH)
MODEL_NAME = type(model.steps[-1][1]).__name__ if hasattr(model, "steps") else type(model).__name__

FEATURE_COLS = ["distance", "month", "dayofweek", "flightType", "agency"]
VALID_CABINS = {"economic", "premium", "firstClass"}
VALID_AGENCIES = {"Rainbow", "CloudFy", "FlyingDrops"}


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME}), 200


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Send a valid JSON object."}), 400

    missing = [col for col in FEATURE_COLS if col not in data]
    if missing:
        return jsonify({"error": "Missing required fields.", "missing": missing}), 400

    try:
        distance = float(data["distance"])
        month = int(data["month"])
        dayofweek = int(data["dayofweek"])
    except (TypeError, ValueError):
        return jsonify({"error": "distance must be numeric; month and dayofweek must be integers."}), 400

    if not math.isfinite(distance) or distance <= 0:
        return jsonify({"error": "distance must be a finite number greater than 0."}), 400
    if not 1 <= month <= 12:
        return jsonify({"error": "month must be between 1 and 12."}), 400
    if not 0 <= dayofweek <= 6:
        return jsonify({"error": "dayofweek must be between 0 (Mon) and 6 (Sun)."}), 400

    flight_type = str(data["flightType"]).strip()
    agency = str(data["agency"]).strip()

    if flight_type not in VALID_CABINS:
        return jsonify({"error": f"flightType must be one of {sorted(VALID_CABINS)}."}), 400
    if agency not in VALID_AGENCIES:
        return jsonify({"error": f"agency must be one of {sorted(VALID_AGENCIES)}."}), 400

    # single-row DataFrame keeps column names aligned with ColumnTransformer
    row = pd.DataFrame([{
        "distance": distance,
        "month": month,
        "dayofweek": dayofweek,
        "flightType": flight_type,
        "agency": agency,
    }])[FEATURE_COLS]

    pred = float(model.predict(row)[0])

    response = {
        "predicted_price": round(pred, 2),
        "input": {
            "distance": distance,
            "month": month,
            "dayofweek": dayofweek,
            "flightType": flight_type,
            "agency": agency,
        },
    }

    # flag combo that never showed up in training data
    if agency == "FlyingDrops" and flight_type != "firstClass":
        response["note"] = "FlyingDrops only had firstClass flights in flights.csv; treat this estimate with caution."

    return jsonify(response), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)  # 0.0.0.0 needed for container port mapping