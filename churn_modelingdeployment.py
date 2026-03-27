import streamlit as st
import pickle
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Custom transformers
class LowerCaseColumns(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        X.columns = X.columns.str.lower()
        return X

class CapValues(BaseEstimator, TransformerMixin):
    def __init__(self, col, upper):
        self.col = col
        self.upper = upper
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        X[self.col] = X[self.col].clip(upper=self.upper)
        return X

class GenderEncode(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        X['gender'] = X['gender'].map({'Male': 1, 'Female': 0})
        return X

# Load model
with open('churn_model.pkl', 'rb') as f:
    model = pickle.load(f)

st.title('🏦 Bank Customer Churn Prediction')

# Input fields
col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input('Credit Score', min_value=300, max_value=850, value=600)
    age = st.number_input('Age', min_value=18, max_value=70, value=35)
    tenure = st.number_input('Tenure (years)', min_value=0, max_value=10, value=5)
    balance = st.number_input('Balance', min_value=0.0, value=50000.0)
    num_products = st.selectbox('Number of Products', [1, 2, 3])

with col2:
    has_cr_card = st.selectbox('Has Credit Card', [1, 0], format_func=lambda x: 'Yes' if x == 1 else 'No')
    is_active = st.selectbox('Is Active Member', [1, 0], format_func=lambda x: 'Yes' if x == 1 else 'No')
    estimated_salary = st.number_input('Estimated Salary', min_value=0.0, value=50000.0)
    geography = st.selectbox('Geography', ['France', 'Germany', 'Spain'])
    gender = st.selectbox('Gender', ['Male', 'Female'])

# Predict
if st.button('Predict'):
    input_data = pd.DataFrame([{
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': has_cr_card,
        'IsActiveMember': is_active,
        'EstimatedSalary': estimated_salary
    }])

    pred = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    if pred == 1:
        st.error(f'⚠️ This customer is likely to churn! (Probability: {prob:.1%})')
    else:
        st.success(f'✅ This customer will stay! (Probability: {1-prob:.1%})')
        