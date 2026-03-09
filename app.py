import streamlit as st
import pandas as pd
import pickle

# Load Model
model = pickle.load(open("model.pkl", "rb"))

st.title("🏠 House Price Prediction App")

st.write("Predict housing prices using Machine Learning")

# User Inputs

overallqual = st.slider("Overall Quality", 1, 10, 5)
grlivarea = st.number_input("Living Area (sq ft)", 500, 5000, 1500)
garagecars = st.slider("Garage Cars", 0, 4, 1)
totalbsmt = st.number_input("Basement Area", 0, 3000, 800)
yearbuilt = st.number_input("Year Built", 1900, 2025, 2000)

# Create DataFrame
input_data = pd.DataFrame({
    "OverallQual":[overallqual],
    "GrLivArea":[grlivarea],
    "GarageCars":[garagecars],
    "TotalBsmtSF":[totalbsmt],
    "YearBuilt":[yearbuilt]
})

# Prediction
if st.button("Predict Price"):

    prediction = model.predict(input_data)

    st.success(f"Estimated House Price: ${prediction[0]:,.2f}")