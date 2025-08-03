import streamlit as st
import numpy as np
import pickle

# Load trained model
model = pickle.load(open('model/model.pkl', 'rb'))

st.title("Loan Approval Prediction System")

# Example inputs:
Gender = st.selectbox('Gender', ['Male', 'Female'])
Married = st.selectbox('Married', ['Yes', 'No'])
Dependents = st.selectbox('Dependents', ['0', '1', '2', '3+'])
Education = st.selectbox('Education', ['Graduate', 'Not Graduate'])
Self_Employed = st.selectbox('Self Employed', ['Yes', 'No'])
ApplicantIncome = st.number_input('Applicant Income', min_value=0)
CoapplicantIncome = st.number_input('Coapplicant Income', min_value=0)
LoanAmount = st.number_input('Loan Amount', min_value=0)
Loan_Amount_Term = st.number_input('Loan Amount Term', min_value=0)
Credit_History = st.selectbox('Credit History', [0, 1])
Property_Area = st.selectbox('Property Area', ['Urban', 'Rural', 'Semiurban'])

# Encode like your training!
Gender = 1 if Gender == 'Male' else 0
Married = 1 if Married == 'Yes' else 0
Dependents = 0 if Dependents == '0' else (1 if Dependents == '1' else (2 if Dependents == '2' else 3))
Education = 1 if Education == 'Graduate' else 0
Self_Employed = 1 if Self_Employed == 'Yes' else 0
Property_Area = 0 if Property_Area == 'Urban' else (1 if Property_Area == 'Rural' else 2)

# Predict button
if st.button('Predict Loan Status'):
    input_data = np.array([[Gender, Married, Dependents, Education, Self_Employed,
                            ApplicantIncome, CoapplicantIncome, LoanAmount,
                            Loan_Amount_Term, Credit_History, Property_Area]])
    prediction = model.predict(input_data)[0]
    result = "✅ Approved" if prediction == 1 else "❌ Rejected"
    st.success(f"Prediction: {result}")