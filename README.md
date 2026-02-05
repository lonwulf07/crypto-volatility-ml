# 📈 Cryptocurrency Volatility Prediction using Machine Learning

This project predicts cryptocurrency market volatility using historical
price and trading data. It applies feature engineering techniques and a
Random Forest regression model to forecast short-term volatility.

------------------------------------------------------------------------

## 🚀 Project Overview

Cryptocurrency markets are highly volatile. This system cleans data,
engineers financial features, trains an ML model, and deploys
predictions using Streamlit.

------------------------------------------------------------------------

## 📊 Dataset

Includes: - Open, High, Low, Close prices - Volume - Market
Capitalization - Cryptocurrency Name - Date

Total records: 72,946

------------------------------------------------------------------------

## 🧠 Features Engineered

-   Daily Returns
-   Rolling Volatility (7, 14, 30 days)
-   Moving Averages
-   Liquidity Ratio
-   Price Range

------------------------------------------------------------------------

## 🤖 Model

Random Forest Regressor

Performance: RMSE ≈ 0.022\
MAE ≈ 0.011\
R² ≈ 0.77

------------------------------------------------------------------------

## 📁 Project Structure

crypto-volatility-ml/
│
├── data/
│ └── crypto_data.csv
│
├── src/
│ ├── clean_data.py
│ ├── feature_engineering.py
│ ├── train_model.py
│ └── eda.py
│
├── models/
│ └── crypto_volatility_model.pkl
│
├── reports/
│ ├── EDA.pdf
│ ├── HLD.pdf
│ ├── LLD.pdf
│ └── Final_Report.pdf
│
├── app.py
├── requirements.txt
└── README.md

------------------------------------------------------------------------

## ▶️ Run

pip install -r requirements.txt\
python src/train_model.py\
streamlit run app.py

------------------------------------------------------------------------

## 👨‍💻 Author

Mohit Sharma