import os
import joblib
import logging
import pandas as pd
from typing import Union, List, Dict

# ============================================
# 🔧 CONFIG
# ============================================

MODEL_PATH = "models/model.pkl"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ============================================
# 🧠 LOAD MODEL (CACHED)
# ============================================

_model = None

def load_model():
    """
    Load model once and cache it
    """
    global _model

    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}")

        logging.info("📦 Loading model...")
        _model = joblib.load(MODEL_PATH)

    return _model


# ============================================
# ✅ INPUT VALIDATION
# ============================================

REQUIRED_FIELDS = [
    "Age", "Fare", "SibSp", "Parch",
    "Sex", "Embarked"
]

def validate_input(data: Dict):
    missing = [field for field in REQUIRED_FIELDS if field not in data]

    if missing:
        raise ValueError(f"❌ Missing fields: {missing}")

    if data.get("Age", 0) <= 0:
        raise ValueError("❌ Age must be positive")

    if data.get("Fare", 0) < 0:
        raise ValueError("❌ Fare cannot be negative")


# ============================================
# 🔄 FEATURE TRANSFORMATION
# ============================================

def transform_input(data: Dict) -> Dict:
    """
    Convert raw input to model-ready format
    """

    df = pd.DataFrame([data])

    # Feature Engineering
    df["FamilySize"] = df["SibSp"] + df["Parch"]
    df["IsAlone"] = (df["FamilySize"] == 0).astype(int)

    # Encode categorical (same as training)
    df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True)

    # Ensure all expected columns exist
    expected_cols = [
        'Age', 'Fare', 'SibSp', 'Parch',
        'Sex_male', 'Embarked_Q', 'Embarked_S',
        'FamilySize', 'IsAlone'
    ]

    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0

    df = df[expected_cols]

    return df


# ============================================
# 🔮 PREDICT FUNCTION
# ============================================

def predict(data: Union[Dict, List[Dict]]):
    """
    Supports:
    - Single prediction → dict
    - Batch prediction → list
    """

    try:
        model = load_model()

        # Normalize input
        if isinstance(data, dict):
            data = [data]

        processed_data = []

        for item in data:
            validate_input(item)
            transformed = transform_input(item)
            processed_data.append(transformed)

        df = pd.concat(processed_data, ignore_index=True)

        predictions = model.predict(df)

        results = [
            {"Survived": int(pred)}
            for pred in predictions
        ]

        logging.info(f"🎯 Predictions done: {results}")

        return results if len(results) > 1 else results[0]

    except Exception as e:
        logging.error(f"❌ Prediction error: {e}")
        raise