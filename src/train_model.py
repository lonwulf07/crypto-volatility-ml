import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from clean_data import clean_data
from feature_engineering import add_features

import joblib

# -------------------------
# Load + prepare data
# -------------------------

df = clean_data("data/crypto_data.csv")
df = add_features(df)

# Select input features
feature_cols = [
    'open',
    'high',
    'low',
    'close',
    'volume',
    'market_cap',
    'ma_7',
    'ma_14',
    'liquidity',
    'price_range',
    'volatility_14d',
    'volatility_30d'
]

X = df[feature_cols]
y = df['volatility_7d']

# -------------------------
# Time-based split (80/20)
# -------------------------

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# -------------------------
# Train Random Forest
# -------------------------

model = RandomForestRegressor(
    n_estimators=400,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# -------------------------
# Predictions
# -------------------------

y_pred = model.predict(X_test)

# -------------------------
# Evaluation
# -------------------------

rmse = mean_squared_error(y_test, y_pred) ** 0.5
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MODEL PERFORMANCE")
print("----------------")
print("RMSE:", rmse)
print("MAE :", mae)
print("R2  :", r2)

joblib.dump(model, "models/crypto_volatility_model.pkl")
print("\nModel saved in models/ folder")