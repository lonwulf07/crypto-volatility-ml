import pandas as pd

def clean_data(path):
    df = pd.read_csv(path)

    # Drop unnecessary index column
    df.drop(columns=['Unnamed: 0'], inplace=True)

    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])

    # Sort by crypto and date (VERY IMPORTANT for time series)
    df = df.sort_values(['crypto_name', 'date'])

    # Rename for consistency
    df.rename(columns={'marketCap': 'market_cap'}, inplace=True)

    return df


if __name__ == "__main__":
    df = clean_data("data/crypto_data.csv")
    print(df.head())
    print(df.dtypes)