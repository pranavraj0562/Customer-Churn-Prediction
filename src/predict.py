
import pickle
import numpy as np
import pandas as pd
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

# Add project root to Python module search path
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

MODEL_PATH = BASE_DIR / "models" / "customer_churn_final.pkl"


def load_artifacts():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def preprocess_customer(customer, artifacts):
    numerical_features = artifacts["numerical_features"]
    categorical_features = artifacts["categorical_features"]

    customer_df = pd.DataFrame([customer])

    # Scale numerical features using training statistics
    numerical_data = customer_df[numerical_features].copy()

    numerical_data = (
        numerical_data - artifacts["train_mean"]
    ) / artifacts["train_std"]

    # One-hot encode categorical features
    categorical_data = pd.get_dummies(
        customer_df[categorical_features],
        dtype=float
    )

    categorical_data = categorical_data.reindex(
        columns=artifacts["categorical_columns"],
        fill_value=0
    )

    return pd.concat(
        [numerical_data, categorical_data],
        axis=1
    ).to_numpy(dtype=float)


def predict_customer(customer):
    artifacts = load_artifacts()

    processed_data = preprocess_customer(
        customer, artifacts
    )

    model = artifacts["model"]
    threshold = artifacts["threshold"]

    probability = float(
        model.predict_proba(processed_data)[0, 1]
    )

    prediction = probability >= threshold

    if probability >= 0.60:
        risk = "High"
    elif probability >= 0.30:
        risk = "Medium"
    else:
        risk = "Low"

    return {
        "churn_prediction": "Yes" if prediction else "No",
        "churn_probability": round(probability * 100, 2),
        "risk_category": risk
    }


if __name__ == "__main__":

    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 5,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.50,
        "TotalCharges": 480.00
    }

    result = predict_customer(sample_customer)

    print("\nCUSTOMER CHURN PREDICTION")
    print("-" * 35)
    print("Prediction:", result["churn_prediction"])
    print("Churn Probability:", result["churn_probability"], "%")
    print("Risk Category:", result["risk_category"])
