import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CLEANING ALL STOCK PRICE FILES")
print("=" * 60)

success = 0
skipped = 0

for file in RAW_DIR.glob("*.csv"):
    fname = file.name

    # Skip non-price reference files
    if fname.lower().startswith("nse_"):
        print(f"Skipping {fname}: reference file")
        skipped += 1
        continue

    try:
        print(f"Cleaning {fname}...")

        df = pd.read_csv(file)

        # Try to detect DATE column
        date_col = None
        for col in df.columns:
            if col.upper() in ["DATE", "TIMESTAMP"]:
                date_col = col
                break

        if date_col is None:
            print(f"Skipping {fname}: No DATE column")
            skipped += 1
            continue

        # Parse date safely
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])
        df = df.sort_values(date_col)
        df = df.set_index(date_col)

        # Ensure CLOSE exists
        close_col = None
        for col in df.columns:
            if col.upper() == "CLOSE":
                close_col = col
                break

        if close_col is None:
            print(f"Skipping {fname}: No CLOSE column")
            skipped += 1
            continue

        # Keep only useful columns
        keep_cols = [c for c in df.columns if c.upper() in ["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME"]]
        df = df[keep_cols]

        # Drop rows with missing CLOSE
        df = df.dropna(subset=[close_col])

        # Save cleaned file
        out_file = CLEAN_DIR / fname
        df.to_csv(out_file)
        success += 1

    except Exception as e:
        print(f"Skipping {fname}: {e}")
        skipped += 1

print("=" * 60)
print("CLEANING SUMMARY")
print(f"Cleaned files : {success}")
print(f"Skipped files : {skipped}")
print(f"Saved to      : {CLEAN_DIR}")
print("=" * 60)
