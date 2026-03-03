import pandas as pd
import joblib
import shap
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# Get project root directory (parent of Model folder)
project_root = Path(__file__).parent.parent

# Load and preprocess german_credit_data.csv
data = pd.read_csv(project_root / "Data" / "german_credit_data.csv")
print(f"Data shape: {data.shape}")

# Drop the index column
data = data.drop("Unnamed: 0", axis=1)

# Create risk label based on credit characteristics
# Higher risk: high credit amount + long duration
# We use a simple heuristic: if credit_amount/duration > median, mark as risky
data["risk_score"] = data["Credit amount"] / data["Duration"]
median_risk = data["risk_score"].median()
data["label"] = (data["risk_score"] > median_risk).astype(int)

print(f"Label distribution:\n{data['label'].value_counts()}")

# Encode categorical variables
categorical_cols = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
data_encoded = pd.get_dummies(data.drop("risk_score", axis=1), columns=categorical_cols, drop_first=True)

print(f"Encoded data shape: {data_encoded.shape}")

X = data_encoded.drop("label", axis=1)
y = data_encoded["label"]

# Train/validation split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert to float64 to avoid SHAP compatibility issues
X_train = X_train.astype(np.float64)
X_test = X_test.astype(np.float64)

# Train model
model = GradientBoostingClassifier()
model.fit(X_train, y_train)

# Evaluate
preds = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, preds)
print(f"AUC: {auc:.3f}")

# SHAP explainer
explainer = shap.Explainer(model, X_train)

# Save artifacts with feature names
model_path = project_root / "Model" / "risk_model.pkl"
explainer_path = project_root / "Model" / "explainer.pkl"

joblib.dump(model, model_path)
joblib.dump(explainer, explainer_path)

# Also save feature names for the API
feature_names = list(X.columns)
joblib.dump(feature_names, project_root / "Model" / "feature_names.pkl")

print("Model, explainer, and feature names saved.")
print(f"Feature names: {feature_names}")
