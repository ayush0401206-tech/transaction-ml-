from flask import Flask, render_template, request, jsonify
from pathlib import Path
from datetime import datetime
import json
import math
import os
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)
model = joblib.load(BASE_DIR / "model" / "fraud_model.pkl")
with open(BASE_DIR / "model" / "metrics.json", "r", encoding="utf-8") as f:
    METRICS = json.load(f)
with open(BASE_DIR / "model" / "model_comparison.json", "r", encoding="utf-8") as f:
    COMPARISON = json.load(f)

@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS)

@app.route("/model-comparison")
def model_comparison():
    return render_template("model_comparison.html", comparison=COMPARISON)

ALLOWED_MERCHANT_CATEGORIES = {
    "Electronics",
    "Food_Dining",
    "Groceries",
    "Luxury_Goods",
    "Online_Services",
    "Transport",
}
ALLOWED_DEVICE_TYPES = {"Android", "iOS", "Web_Browser"}
NUMERIC_LIMITS = {
    "amount": (2.58, 7987.24),
    "distance_from_home": (0.0123, 4.8088),
    "avg_spending_habit": (-36.68, 200.55),
}


def parse_finite_float(value, field_name):
    """Parse a finite float, rejecting booleans, NaN, and infinity."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number.")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must be a finite number.")
    return parsed


def parse_bool(value, field_name):
    """Parse strict boolean or 0/1/string flag values without treating 'false' as True."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1", "yes"):
            return True
        if normalized in ("false", "0", "no"):
            return False
    raise ValueError(f"{field_name} must be a boolean.")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400
    try:
        raw_timestamp = data["timestamp"]
        if not isinstance(raw_timestamp, str) or not raw_timestamp.strip():
            return jsonify({"error": "Please provide a valid transaction timestamp."}), 400
        timestamp = datetime.fromisoformat(raw_timestamp)

        # Keep inputs within the observed dataset ranges to avoid unsupported extrapolation.
        parsed_numeric = {}
        for key, (low, high) in NUMERIC_LIMITS.items():
            value = parse_finite_float(data[key], key.replace("_", " ").title())
            if not low <= value <= high:
                return jsonify({"error": f"{key.replace('_', ' ').title()} must be between {low} and {high}, based on the dataset range."}), 400
            parsed_numeric[key] = value

        merchant_category = data["merchant_category"]
        if not isinstance(merchant_category, str) or merchant_category not in ALLOWED_MERCHANT_CATEGORIES:
            return jsonify({"error": "Please choose a valid merchant category."}), 400
        device_type = data["device_type"]
        if not isinstance(device_type, str) or device_type not in ALLOWED_DEVICE_TYPES:
            return jsonify({"error": "Please choose a valid device type."}), 400

        is_weekend = parse_bool(data["is_weekend"], "Weekend flag")
        is_night_transaction = parse_bool(data["is_night_transaction"], "Night transaction flag")

        row = pd.DataFrame([{
            "Transaction_Hour": timestamp.hour,
            "Day_of_Week": timestamp.weekday(),
            "Month": timestamp.month,
            "Amount": parsed_numeric["amount"],
            "Merchant_Category": merchant_category,
            "Distance_from_Home": parsed_numeric["distance_from_home"],
            "Device_Type": device_type,
            "Avg_Spending_Habit": parsed_numeric["avg_spending_habit"],
            "Is_Weekend": int(is_weekend),
            "Is_Night_Transaction": int(is_night_transaction),
        }])
        prediction = int(model.predict(row)[0])
        probabilities = model.predict_proba(row)[0]
        classes = list(model.named_steps["classifier"].classes_)
        fraud_probability = float(probabilities[classes.index(1)]) if 1 in classes else 0.0
        normal_probability = float(probabilities[classes.index(0)]) if 0 in classes else 0.0
        return jsonify({
            "prediction": "Suspicious" if prediction == 1 else "Normal",
            "class_id": prediction,
            "fraud_probability": round(fraud_probability * 100, 2),
            "normal_probability": round(normal_probability * 100, 2),
            "disclaimer": "This is a model prediction for an academic project, not a definitive fraud determination."
        })
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Please complete all fields with valid values."}), 400

if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
