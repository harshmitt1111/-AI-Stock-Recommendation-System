"""Normalise every raw price file into data/cleaned/<SYMBOL>.csv.

All format handling lives in core.prices.load_price_file; this script just
applies it to each raw file and reports what happened.
"""

from pathlib import Path

from core.config import cfg
from core.prices import load_price_file, save_price_file

RAW_DIR = cfg.paths.raw
# Every downstream script reads data/cleaned. This used to write to
# data/clean, so the pipeline silently ran on stale files.
CLEAN_DIR = cfg.paths.cleaned

print("=" * 60)
print("CLEANING ALL STOCK PRICE FILES")
print("=" * 60)

success, skipped = 0, 0

for file in sorted(RAW_DIR.glob("*.csv")):
    if file.name.lower().startswith("nse_"):
        print(f"Skipping {file.name}: reference file")
        skipped += 1
        continue

    try:
        df = load_price_file(file)
    except Exception as e:
        print(f"Skipping {file.name}: {e}")
        skipped += 1
        continue

    if df.empty:
        print(f"Skipping {file.name}: no valid rows")
        skipped += 1
        continue

    save_price_file(df, CLEAN_DIR / file.name)
    success += 1

print("=" * 60)
print("CLEANING SUMMARY")
print(f"Cleaned files : {success}")
print(f"Skipped files : {skipped}")
print(f"Saved to      : {CLEAN_DIR}")
print("=" * 60)
