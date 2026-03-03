from fastapi import FastAPI, Request
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

app = FastAPI(title="AI Risk Prediction Engine")

# Get project root directory
project_root = Path(__file__).parent.parent

# Load artifacts
model = joblib.load(project_root / "Model" / "risk_model.pkl")
explainer = joblib.load(project_root / "Model" / "explainer.pkl")
feature_names = joblib.load(project_root / "Model" / "feature_names.pkl")


class RiskInput(BaseModel):
    age: int
    sex: str
    job: int
    housing: str
    saving_accounts: str
    checking_account: str
    credit_amount: float
    duration: int
    purpose: str


def preprocess_input(data: RiskInput) -> pd.DataFrame:
    df = pd.DataFrame([{
        "Age": data.age,
        "Job": data.job,
        "Credit amount": data.credit_amount,
        "Duration": data.duration,
        "Sex": data.sex,
        "Housing": data.housing,
        "Saving accounts": data.saving_accounts,
        "Checking account": data.checking_account,
        "Purpose": data.purpose,
    }])

    categorical_cols = [
        "Sex", "Housing", "Saving accounts",
        "Checking account", "Purpose"
    ]

    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    for col in feature_names:
        if col not in df_encoded.columns:
            df_encoded[col] = 0

    df_encoded = df_encoded[feature_names].astype(np.float64)
    return df_encoded


@app.post("/predict")
async def predict_risk(data: RiskInput, request: Request):
    # ---- request info ----
    client_host = request.client.host if request.client else None
    user_agent = request.headers.get("user-agent")
    raw_body = await request.body()  # optional

    # ---- model logic ----
    df = preprocess_input(data)

    risk_score = model.predict_proba(df)[0][1]

    shap_values = explainer(df)
    feature_importance = dict(
        zip(df.columns, shap_values.values[0])
    )

    risk_level = (
        "HIGH" if risk_score > 0.7
        else "MEDIUM" if risk_score > 0.4
        else "LOW"
    )

    top_drivers = sorted(
        feature_importance.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:3]

    return {
        "risk_score": round(float(risk_score), 3),
        "risk_level": risk_level,
        "top_drivers": top_drivers,
        "client_ip": client_host,
        "user_agent": user_agent,
    }


@app.get("/")
def root():
    return {
        "message": "AI Risk Prediction Engine API",
        "version": "1.0"
    }
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)