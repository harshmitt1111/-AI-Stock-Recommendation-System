import yfinance as yf
import pandas as pd
import os
from concurrent.futures import ThreadPoolExecutor

# -----------------------------
# SETTINGS
# -----------------------------

DATA_FOLDER = "data/raw"
UNIVERSE_FILE = "data/universe/nifty_100_plus.csv"
START_DATE = "2015-01-01"
MAX_WORKERS = 10

os.makedirs(DATA_FOLDER, exist_ok=True)

# -----------------------------
# LOAD STOCK LIST
# -----------------------------

df = pd.read_csv(UNIVERSE_FILE)
stocks = df.iloc[:, 0].dropna().tolist()

print(f"Total stocks in universe: {len(stocks)}")


# -----------------------------
# DOWNLOAD / UPDATE FUNCTION
# -----------------------------

def process_stock(symbol):

    file_path = os.path.join(DATA_FOLDER, f"{symbol}.csv")

    try:

        # -------------------------
        # UPDATE EXISTING STOCK
        # -------------------------

        if os.path.exists(file_path):

            old_df = pd.read_csv(file_path)

            last_date = old_df["Date"].iloc[-1]

            print(f"Updating {symbol} from {last_date}...")

            new_df = yf.download(
                symbol,
                start=last_date,
                progress=False,
                auto_adjust=True
            )

            if new_df.empty:
                print(f"No new data for {symbol}")
                return

            new_df = new_df.iloc[1:]

            updated_df = pd.concat([old_df, new_df])

            updated_df.to_csv(file_path, index=False)

            print(f"Updated {symbol}")

        # -------------------------
        # DOWNLOAD NEW STOCK
        # -------------------------

        else:

            print(f"Downloading {symbol}...")

            df = yf.download(
                symbol,
                start=START_DATE,
                progress=False,
                auto_adjust=True
            )

            if df.empty:
                print(f"Failed (empty data): {symbol}")
                return

            df.to_csv(file_path)

            print(f"Saved {symbol}")

    except Exception as e:

        print(f"Error downloading {symbol}: {e}")


# -----------------------------
# PARALLEL PROCESSING
# -----------------------------

print(f"\nStarting parallel download with {MAX_WORKERS} workers...\n")

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    executor.map(process_stock, stocks)

print("\nAll downloads completed.")