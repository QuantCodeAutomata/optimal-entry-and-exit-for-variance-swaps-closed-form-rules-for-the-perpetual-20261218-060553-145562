"""Helpers that write aggregate result tables, metrics and static figures into results/."""

import json
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    """Write an aggregate table (rows are parameter points or models, never dates) to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=index, float_format="%.8g")
    return path


def save_metrics(metrics: dict, name: str) -> Path:
    """Write a dictionary of scalar summary metrics to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(metrics, indent=2, default=float))
    return path


def figure_path(name: str) -> Path:
    """Path of a static figure results/<name>.png."""
    RESULTS_DIR.mkdir(exist_ok=True)
    return RESULTS_DIR / f"{name}.png"
