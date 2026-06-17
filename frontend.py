import streamlit as st
import joblib
import pandas as pd

model = joblib.load(
    "loan_risk_model.pkl"
)

st.title("🏦 Loan Risk Prediction")

age = st.number_input(
    "Age",
    min_value=18,
    max_value=80
)

income = st.number_input(
    "Monthly Income"
)

credit_score = st.number_input(
    "Credit Score"
)

existing_loans = st.number_input(
    "Existing Loans"
)

loan_amount = st.number_input(
    "Loan Amount"
)

employment_years = st.number_input(
    "Employment Years"
)

if st.button("Predict Risk"):

    data = pd.DataFrame({
        "age":[age],
        "income":[income],
        "credit_score":[credit_score],
        "existing_loans":[existing_loans],
        "loan_amount":[loan_amount],
        "employment_years":[employment_years]
    })

    risk_score = model.predict(data)[0]

    st.success(
        f"Risk Score: {risk_score:.2f}"
    )

    if risk_score < 30:
        st.success("🟢 Low Risk")

    elif risk_score < 60:
        st.warning("🟡 Medium Risk")

    else:
        st.error("🔴 High Risk")