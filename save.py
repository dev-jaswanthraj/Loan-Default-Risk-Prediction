import joblib
from train import best_model

joblib.dump(
    best_model,
    "loan_risk_model.pkl"
)