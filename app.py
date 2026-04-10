import pickle
import pandas as pd
import streamlit as st

model = pickle.load(open("car_price_model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# inputs
present_price = st.number_input("Present Price")
kms_driven = st.number_input("Kms Driven")
owner = st.selectbox("Owner", [0,1,2,3])
year = st.number_input("Year")
car_age = 2026 - year

fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel"])
seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

# one-hot encoding manually BUT safely
input_dict = {
    "Present_Price": present_price,
    "Kms_Driven": kms_driven,
    "Owner": owner,
    "Car_Age": car_age,
    "Fuel_Type_Diesel": 1 if fuel_type == "Diesel" else 0,
    "Fuel_Type_Petrol": 1 if fuel_type == "Petrol" else 0,
    "Seller_Type_Individual": 1 if seller_type == "Individual" else 0,
    "Transmission_Manual": 1 if transmission == "Manual" else 0
}

input_df = pd.DataFrame([input_dict])

# 🔥 THIS LINE FIXES EVERYTHING
input_df = input_df.reindex(columns=columns, fill_value=0)


if st.button("Predict"):
    prediction = model.predict(input_df)
    st.success(f"Price: {prediction[0]:.2f} lakhs")