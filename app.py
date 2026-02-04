import streamlit as st
import pandas as pd
import joblib

# ---------------- Load saved models ----------------
model = joblib.load("model.pkl")
encoder = joblib.load("encoder.pkl")
scaler = joblib.load("scalar.pkl")

# ---------------- App UI ----------------
st.title("Customer Churn Prediction")
st.write("Enter customer details to predict whether the customer will exit or not.")

geography = st.selectbox("Geography", ["France", "Spain", "Germany"])
gender = st.selectbox("Gender", ["Female", "Male"])

credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=600)
age = st.number_input("Age", min_value=18, max_value=100, value=30)
tenure = st.number_input("Tenure (years)", min_value=0, max_value=10, value=3)
balance = st.number_input("Balance", min_value=0.0, value=1000.0)
num_of_products = st.number_input("Number of Products", min_value=1, max_value=4, value=1)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])
estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=50000.0)

# ---------------- Prediction ----------------
if st.button("Predict Churn"):

    # Create input dataframe
    input_data = pd.DataFrame({
        "Geography": [geography],
        "Gender": [gender],
        "CreditScore": [credit_score],
        "Age": [age],
        "Tenure": [tenure],
        "Balance": [balance],
        "NumOfProducts": [num_of_products],
        "HasCrCard": [has_cr_card],
        "IsActiveMember": [is_active_member],
        "EstimatedSalary": [estimated_salary]
    })

    # Columns used during training
    cat_cols = ["Geography", "Gender"]
    num_cols = [
        "CreditScore", "Age", "Tenure", "Balance",
        "NumOfProducts", "HasCrCard",
        "IsActiveMember", "EstimatedSalary"
    ]

    # Encode categorical features
    encoded_cat = encoder.transform(input_data[cat_cols])
    encoded_cat_df = pd.DataFrame(
        encoded_cat,
        columns=encoder.get_feature_names_out(cat_cols)
    )

    # Combine numeric + encoded features
    combined_input = pd.concat(
        [
            input_data[num_cols].reset_index(drop=True),
            encoded_cat_df.reset_index(drop=True)
        ],
        axis=1
    )

    # Scale full feature set
    final_input = scaler.transform(combined_input)

    # Predict probability
    churn_probability = model.predict_proba(final_input)[0][1]

    # Convert probability → class
    churn_prediction = 1 if churn_probability >= 0.5 else 0
    label = "Exit" if churn_prediction == 1 else "Not Exit"

    # Display results
    st.subheader("Prediction Result")
    st.write(f"Prediction (0 = Not Exit, 1 = Exit): **{churn_prediction}**")

    if churn_prediction == 1:
        st.error("⚠️ High Risk: Customer Likely to Exit")
    else:
        st.success("✅ Low Risk: Customer Likely to Stay")

    st.info(f"Churn Probability: {churn_probability:.2f}")
