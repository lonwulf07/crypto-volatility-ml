import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from clean_data import clean_data

# Load cleaned data
df = clean_data("data/crypto_data.csv")

# Pick one major crypto for visualization (Bitcoin)
btc = df[df['crypto_name'] == 'Bitcoin']

# -----------------------------
# 1. Price Trend
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(btc['date'], btc['close'])
plt.title("Bitcoin Closing Price Over Time")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()

# -----------------------------
# 2. Daily Returns
# -----------------------------
btc['return'] = btc['close'].pct_change()

plt.figure(figsize=(6,4))
sns.histplot(btc['return'].dropna(), bins=50, kde=True)
plt.title("Bitcoin Daily Returns Distribution")
plt.show()

# -----------------------------
# 3. Rolling Volatility (7 days)
# -----------------------------
btc['volatility_7d'] = btc['return'].rolling(7).std()

plt.figure(figsize=(10,5))
plt.plot(btc['date'], btc['volatility_7d'])
plt.title("Bitcoin 7-Day Rolling Volatility")
plt.show()

# -----------------------------
# 4. Correlation Heatmap
# -----------------------------
features = ['open','high','low','close','volume','market_cap']
plt.figure(figsize=(8,6))
sns.heatmap(btc[features].corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation (Bitcoin)")
plt.show()