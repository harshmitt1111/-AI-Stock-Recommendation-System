import pandas as pd
import yfinance as yf

print("Downloading NIFTY data...")

df = yf.download("^NSEI", start="2010-01-01")

df["returns"] = df["Close"].pct_change()
df["volatility"] = df["returns"].rolling(20).std()

df["ma50"] = df["Close"].rolling(50).mean()
df["ma200"] = df["Close"].rolling(200).mean()

# Drop missing values first
df = df.dropna()

# Label regimes
def label_regime(row):

    ma50 = float(row["ma50"].iloc[0])
    ma200 = float(row["ma200"].iloc[0])

    if ma50 > ma200:
        return 1   # Bull
    elif ma50 < ma200:
        return -1  # Bear
    else:
        return 0   # Sideways


df["regime"] = df.apply(label_regime, axis=1)

df.to_csv("regime/regime_dataset.csv")

print("Regime dataset saved successfully")
print("Dataset shape:", df.shape)