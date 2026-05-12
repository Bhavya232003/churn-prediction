"""
Download the Olist Brazilian E-commerce dataset from Kaggle.

SETUP INSTRUCTIONS:
1. Go to https://www.kaggle.com/settings/account -> Create New Token -> downloads kaggle.json
2. Place kaggle.json in: C:\\Users\\<your_username>\\.kaggle\\kaggle.json
3. Run this script: .venv\\Scripts\\python download_data.py

Alternatively, manually download from:
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
and extract all CSV files into data/raw/
"""
from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
DATASET_SLUG = "olistbr/brazilian-ecommerce"

REQUIRED_FILES = [
    "olist_customers_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_products_dataset.csv",
    "product_category_name_translation.csv",
    "olist_order_reviews_dataset.csv",
]


def check_existing() -> list[str]:
    """Returns list of missing required files."""
    return [f for f in REQUIRED_FILES if not (RAW_DIR / f).exists()]


def download_via_kaggle() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset '{DATASET_SLUG}' from Kaggle...")
    result = subprocess.run(
        [sys.executable, "-m", "kaggle", "datasets", "download",
         "-d", DATASET_SLUG, "-p", str(RAW_DIR), "--unzip"],
        capture_output=False,
    )
    if result.returncode != 0:
        print("\nERROR: kaggle download failed.")
        print_manual_instructions()
        sys.exit(1)


def print_manual_instructions() -> None:
    print("\n" + "="*60)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("="*60)
    print(f"1. Visit: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce")
    print(f"2. Click 'Download' (requires free Kaggle account)")
    print(f"3. Extract all CSV files into:")
    print(f"   {RAW_DIR}")
    print(f"\nRequired files:")
    for f in REQUIRED_FILES:
        print(f"   - {f}")
    print("="*60 + "\n")


def main() -> None:
    missing = check_existing()
    if not missing:
        print("All required data files already present in data/raw/")
        return

    print(f"Missing {len(missing)} required files: {missing}")

    # Check if kaggle.json is configured
    kaggle_cfg = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_cfg.exists():
        print(f"\nKaggle API key not found at: {kaggle_cfg}")
        print_manual_instructions()
        sys.exit(1)

    download_via_kaggle()

    missing_after = check_existing()
    if missing_after:
        print(f"Still missing after download: {missing_after}")
        sys.exit(1)
    else:
        print(f"\nSuccess! All {len(REQUIRED_FILES)} data files are ready in {RAW_DIR}")


if __name__ == "__main__":
    main()
