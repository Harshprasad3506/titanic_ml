from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import logging
import os

# ============================================
# 🔧 CONFIG
# ============================================

MODEL_PATH = "models/model.pkl"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ============================================
# 🧠 LOAD MODEL (SAFE + CACHED)
# ============================================

_model = None

def load_model():
    global _model

    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}")

        logging.info("📦 Loading model...")
        _model = joblib.load(MODEL_PATH)

    return _model


# ============================================
# 🚀 FASTAPI APP
# ============================================

app = FastAPI(
    title="🚢 Titanic Survival Prediction API",
    description="Predict survival using ML model",
    version="1.0.0"
)

# ============================================
# 📦 INPUT SCHEMA (VALIDATION)
# ============================================

class Passenger(BaseModel):
    Age: float = Field(..., gt=0, example=25)
    Fare: float = Field(..., ge=0, example=100)
    SibSp: int = Field(..., ge=0, example=1)
    Parch: int = Field(..., ge=0, example=0)

    Sex_male: int = Field(..., ge=0, le=1, example=1)
    Embarked_Q: int = Field(..., ge=0, le=1, example=0)
    Embarked_S: int = Field(..., ge=0, le=1, example=1)


# ============================================
# 🏠 ROOT
# ============================================

@app.get("/")
def home():
    return {
        "status": "success",
        "message": "🚢 Titanic ML API running"
    }


# ============================================
# ❤️ HEALTH CHECK
# ============================================

@app.get("/health")
def health():
    return {"status": "ok"}


# ============================================
# 🔮 PREDICTION
# ============================================

@app.post("/predict")
def predict(passenger: Passenger):

    try:
        logging.info(f"📥 Input received: {passenger.dict()}")

        model = load_model()

        # Convert input to DataFrame
        data = pd.DataFrame([passenger.dict()])

        # Feature Engineering
        data["FamilySize"] = data["SibSp"] + data["Parch"]
        data["IsAlone"] = (data["FamilySize"] == 0).astype(int)

        # Ensure column order
        expected_cols = [
            'Age', 'Fare', 'SibSp', 'Parch',
            'Sex_male', 'Embarked_Q', 'Embarked_S',
            'FamilySize', 'IsAlone'
        ]

        data = data[expected_cols]

        # Prediction
        prediction = model.predict(data)[0]

        result = int(prediction)

        logging.info(f"🎯 Prediction: {result}")

        return {
            "success": True,
            "prediction": result
        }

    except Exception as e:
        logging.error(f"❌ Prediction failed: {e}")

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ============================================
# 🚀 RUN (OPTIONAL)
# ============================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )