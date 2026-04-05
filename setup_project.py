import os

# Project name
project_name = "titanic_ml"

# Folder structure
folders = [
    "data/raw",
    "data/processed",
    "src",
    "models",
    "app",
    "notebooks"
]

# Files with starter content
files = {
    "src/data_preprocessing.py": """import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def preprocess(data):
    # TODO: add preprocessing
    return data

def save_data(data, path):
    data.to_csv(path, index=False)
""",

    "src/train.py": """from sklearn.ensemble import RandomForestClassifier
import joblib

def train_model(X, y):
    model = RandomForestClassifier()
    model.fit(X, y)
    return model

# Example usage (replace with real pipeline)
if __name__ == "__main__":
    print("Training script running...")
""",

    "src/predict.py": """import joblib

def load_model(path):
    return joblib.load(path)

def predict(model, data):
    return model.predict(data)
""",

    "app/main.py": """from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("models/model.pkl")

@app.get("/")
def home():
    return {"message": "Titanic ML API running 🚀"}

@app.post("/predict")
def predict(data: dict):
    prediction = model.predict([list(data.values())])
    return {"prediction": int(prediction[0])}
""",

    "requirements.txt": """pandas
numpy
scikit-learn
fastapi
uvicorn
mlflow
shap
joblib
""",

    "Dockerfile": """FROM python:3.10

WORKDIR /app

COPY . .

RUN pip install -r requirements.txt

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
""",

    ".gitignore": """venv/
__pycache__/
*.pyc
models/*.pkl
.env
""",

    "README.md": """# Titanic ML Project 🚀

This is a production-level ML project with:
- Data preprocessing
- Model training
- FastAPI deployment
- Docker support

## Run API
uvicorn app.main:app --reload
"""
}

# Create project root
if not os.path.exists(project_name):
    os.makedirs(project_name)

# Create folders
for folder in folders:
    path = os.path.join(project_name, folder)
    os.makedirs(path, exist_ok=True)

# Create files
for file_path, content in files.items():
    full_path = os.path.join(project_name, file_path)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(content)

print(f"✅ Project '{project_name}' structure created successfully!")