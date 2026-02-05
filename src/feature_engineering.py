import pandas as pd
import numpy as np
from clean_data import clean_data

def add_features(df):

    # Group by each crypto
    df['return'] = df.groupby('crypto_name')['close'].pct_change()

    # Rolling volatility (7 days) - TARGET
    df['volatility_7d'] = (
        df.groupby('crypto_name')['return']
        .rolling(7)
        .std()
        .reset_index(0, drop=True)
    )
    
    # Longer term volatility
    df['volatility_14d'] = (
        df.groupby('crypto_name')['return']
        .rolling(14)
        .std()
        .reset_index(0, drop=True)
    )

    df['volatility_30d'] = (
        df.groupby('crypto_name')['return']
        .rolling(30)
        .std()
        .reset_index(0, drop=True)
    )

    # Moving averages
    df['ma_7'] = (
        df.groupby('crypto_name')['close']
        .rolling(7)
        .mean()
        .reset_index(0, drop=True)
    )

    df['ma_14'] = (
        df.groupby('crypto_name')['close']
        .rolling(14)
        .mean()
        .reset_index(0, drop=True)
    )

    # Liquidity ratio
    df['liquidity'] = df['volume'] / df['market_cap']

    # Daily price range
    df['price_range'] = df['high'] - df['low']

    # Replace infinite values with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop NaNs
    df.dropna(inplace=True)

    return df


if __name__ == "__main__":
    df = clean_data("data/crypto_data.csv")
    df = add_features(df)

    print(df.head())
    print("\nColumns now:")
    print(df.columns)