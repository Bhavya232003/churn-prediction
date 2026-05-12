"""Olist data loader module."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_olist_data(file_map: dict[str, Path]) -> dict[str, pd.DataFrame]:
    """Load all Olist CSV files into a dictionary of DataFrames."""
    datasets: dict[str, pd.DataFrame] = {}
    for name, path in file_map.items():
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Missing dataset file: {path}\n"
                "Please download the Olist dataset from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce "
                "and place the CSV files in data/raw/"
            )
        datasets[name] = pd.read_csv(path, parse_dates=True, low_memory=False)
    return datasets
