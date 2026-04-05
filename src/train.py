import os
import pandas as pd
import logging

# ============================================
# 🔧 LOGGING CONFIG
# ============================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ============================================
# 📥 LOAD DATA
# ============================================

def load_data(path: str) -> pd.DataFrame:
    """
    Load dataset safely
    """
    try:
        if not os.path.exists(path):
            raise FileNotFoundError(f"❌ File not found: {path}")

        df = pd.read_csv(path)
        logging.info(f"📊 Data loaded: {df.shape}")

        return df

    except Exception as e:
        logging.error(f"❌ Failed to load data: {e}")
        raise


# ============================================
# 🧹 PREPROCESS DATA
# ============================================

def preprocess(data: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess Titanic dataset
    """

    try:
        df = data.copy()

        # ==========================
        # ✅ REQUIRED COLUMN CHECK
        # ==========================
        required_cols = ["Age", "Fare", "SibSp", "Parch", "Sex", "Embarked"]
        missing = [col for col in required_cols if col not in df.columns]

        if missing:
            raise ValueError(f"❌ Missing required columns: {missing}")

        # ==========================
        # 🗑️ DROP USELESS COLUMNS
        # ==========================
        drop_cols = ["Name", "Ticket", "PassengerId", "Cabin"]
        df = df.drop(columns=[col for col in drop_cols if col in df.columns])

        # ==========================
        # 🧼 HANDLE MISSING VALUES
        # ==========================
        df["Age"] = df["Age"].fillna(df["Age"].median())
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())
        df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

        # ==========================
        # 🧠 FEATURE ENGINEERING
        # ==========================
        df["FamilySize"] = df["SibSp"] + df["Parch"]
        df["IsAlone"] = (df["FamilySize"] == 0).astype(int)

        # ==========================
        # 🔤 ENCODE CATEGORICAL
        # ==========================
        df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True)

        # ==========================
        # ⚠️ FINAL CHECK
        # ==========================
        if df.isnull().sum().sum() > 0:
            logging.warning("⚠️ Dataset still contains missing values")

        logging.info(f"✅ Preprocessing completed: {df.shape}")

        return df

    except Exception as e:
        logging.error(f"❌ Preprocessing failed: {e}")
        raise


# ============================================
# 💾 SAVE PROCESSED DATA (OPTIONAL)
# ============================================

def save_data(df: pd.DataFrame, path: str = "data/processed/clean.csv"):
    """
    Save cleaned dataset
    """
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)

        logging.info(f"💾 Processed data saved at: {path}")

    except Exception as e:
        logging.error(f"❌ Failed to save data: {e}")
        raise