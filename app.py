import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Bank Marketing Predictor",
    layout="wide"
)

model_data = joblib.load(
    Path(__file__).with_name("model.joblib")
)

model = model_data["model"]
scaler = model_data["scaler"]
feature_columns = model_data["feature_columns"]
numeric_features = model_data["numeric_features"]
categories = model_data["categories"]

st.title("Bank Marketing Predictor")

st.write(
    "Predict whether a bank client will "
    "subscribe to a term deposit."
)

with st.form("customer_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Customer Information")

        age = st.number_input("Age", 18, 95, 35)
        job = st.selectbox("Job", categories["job"])
        marital = st.selectbox("Marital Status", categories["marital"])
        education = st.selectbox("Education", categories["education"])
        balance = st.number_input("Account Balance (€)", -8019, 102127, 1000)
        default = st.selectbox("Credit Default", categories["default"])
        housing = st.selectbox("Housing Loan", categories["housing"])
        loan = st.selectbox("Personal Loan", categories["loan"])

    with col2:
        st.subheader("Campaign Information")

        contact = st.selectbox("Contact Type", categories["contact"])
        day = st.number_input("Contact Day", 1, 31, 15)
        month = st.selectbox("Contact Month", categories["month"])
        campaign = st.number_input("Current Campaign Contacts", 1, 63, 1)
        pdays = st.number_input("Days Since Previous Contact", -1, 871, -1)
        previous = st.number_input("Previous Contacts", 0, 275, 0)
        poutcome = st.selectbox(
            "Previous Campaign Outcome",
            categories["poutcome"],
            index=categories["poutcome"].index("unknown")
        )

        st.caption("pdays = -1 means no previous contact.")

    submitted = st.form_submit_button("Predict")

if submitted:

    customer = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": day,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome
    }])

    customer["previously_contacted"] = (
        customer["pdays"] != -1
    ).astype(int)

    for col in categories:
        customer[col] = pd.Categorical(
            customer[col],
            categories=categories[col]
        )

    customer = pd.get_dummies(
        customer,
        columns=list(categories),
        drop_first=True,
        dtype=int
    )

    customer = customer.reindex(
        columns=feature_columns,
        fill_value=0
    )

    customer[numeric_features] = scaler.transform(
        customer[numeric_features]
    )

    prediction = model.predict(customer)[0]

    if prediction == 1:
        st.success("Prediction: YES — Likely to subscribe.")
    else:
        st.info("Prediction: NO — Unlikely to subscribe.")

st.divider()
st.caption("Team Monterey | Linear SVM | Bank Marketing Dataset")
