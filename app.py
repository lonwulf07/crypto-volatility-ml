import streamlit as st
import numpy as np
import joblib

model = joblib.load("models/crypto_volatility_model.pkl")

st.set_page_config(page_title="Crypto Volatility Predictor", layout="centered")

st.title("📈 Crypto Volatility Prediction App")

st.write("Enter market values to predict 7-day volatility:")

open_p = st.number_input("Open Price", value=100.0)
high = st.number_input("High Price", value=105.0)
low = st.number_input("Low Price", value=95.0)
close = st.number_input("Close Price", value=102.0)
volume = st.number_input("Volume", value=1000000.0)
market_cap = st.number_input("Market Cap", value=500000000.0)

ma7 = st.number_input("7-Day Moving Average", value=100.0)
ma14 = st.number_input("14-Day Moving Average", value=98.0)

liquidity = volume / market_cap if market_cap != 0 else 0
price_range = high - low

vol14 = st.number_input("14-Day Volatility", value=0.02)
vol30 = st.number_input("30-Day Volatility", value=0.03)

if st.button("Predict Volatility"):
    data = np.array([[open_p, high, low, close, volume, market_cap,
                      ma7, ma14, liquidity, price_range, vol14, vol30]])

    prediction = model.predict(data)[0]

    st.success(f"Predicted 7-Day Volatility: {prediction:.5f}")