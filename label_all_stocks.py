import pandas as pd

from core.config import cfg

# Load combined features
df = pd.read_csv(
    cfg.paths.features / "all_stock_features.csv",
    index_col=0,
    parse_dates=True
)

# Future 12-month return
df["Future_Return_12m"] = (
    df.groupby("Ticker")["Close"].shift(-252) / df["Close"] - 1
)

# Drop rows without future data
df = df.dropna(subset=["Future_Return_12m"])

# Label the top 30% of stocks *on each date*. A single cutoff over the whole
# 2015-2025 history mixed bull and bear years: in a strong year most stocks
# were labelled winners, and the cutoff itself used future returns.
pct = df.groupby(df.index)["Future_Return_12m"].rank(pct=True)
df["Target"] = (pct > 0.70).astype(int)

df.to_csv(cfg.paths.features / "all_stock_labeled.csv")

print("All stocks labeled together.")
print(df[["Ticker", "Future_Return_12m", "Target"]].head())
