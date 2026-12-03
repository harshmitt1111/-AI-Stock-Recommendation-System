"""Loading and saving daily price files.

The repo contains price CSVs in several shapes, all produced by yfinance:

1. Flat:            Date,Close,High,Low,Open,Volume
2. Three-row header (yfinance >= 0.2.51 with multi-index columns):
                    Price,Close,High,...
                    Ticker,TCS.NS,TCS.NS,...
                    Date,,,...
3. Legacy/corrupt:  Date,Adj Close,Close,...,"('Close', 'HAL.NS')",...
                    ,ABB.NS,ABB.NS,...
   Produced by the old threaded downloader appending multi-index frames. The
   tuple-named columns hold *another stock's* prices and the rows they were
   appended on have no date, so both are dropped.

`load_price_file` reads any of these and returns one canonical frame:
DatetimeIndex named "Date", columns Open/High/Low/Close/Volume, sorted,
de-duplicated, with Close = dividend/split-adjusted close when available.
"""

from pathlib import Path

import pandas as pd

PRICE_COLS = ["Open", "High", "Low", "Close", "Volume"]


def _read_raw(path):
    with open(path) as f:
        first, second = f.readline(), f.readline()

    if first.startswith("Price,"):
        # yfinance multi-index export: row 0 = field, row 1 = ticker, row 2 = "Date"
        df = pd.read_csv(path, header=0, skiprows=[1, 2])
        return df.rename(columns={"Price": "Date"})

    if second.startswith(",") or second.startswith("Ticker,"):
        # Second line is a ticker row, not data
        return pd.read_csv(path, header=0, skiprows=[1])

    return pd.read_csv(path)


def load_price_file(path):
    df = _read_raw(path)

    # Drop stringified tuple columns: these contain a different ticker's data
    df = df[[c for c in df.columns if not str(c).startswith("(")]]

    date_col = next(
        (c for c in df.columns if str(c).lower() in {"date", "datetime", "timestamp"}),
        df.columns[0],
    )
    df = df.rename(columns={date_col: "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    # Normalise column names (CLOSE -> Close, adj close -> Adj Close)
    df.columns = [str(c).strip().title() for c in df.columns]

    # Prefer the adjusted close so splits/dividends are not treated as crashes
    if "Adj Close" in df.columns:
        df["Close"] = df["Adj Close"]

    missing = [c for c in ["Close"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")

    keep = [c for c in PRICE_COLS if c in df.columns]
    df = df[["Date"] + keep]
    for c in keep:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")

    df = (
        df.dropna(subset=["Close"])
        .drop_duplicates(subset="Date", keep="last")
        .sort_values("Date")
        .set_index("Date")
    )
    df = df[df["Close"] > 0]
    return df


def save_price_file(df, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.index.name = "Date"
    df.to_csv(path)


def symbol_from_path(path):
    """data/cleaned/TCS.NS.csv -> TCS.NS"""
    return Path(path).name[: -len(".csv")]
