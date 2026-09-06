"""
I/O Serialization Handler
=========================
Handles reading and writing of Parquet feature tables, Joblib models, and JSON lookup tables.
"""

from pathlib import Path
from typing import Any
import json
import joblib
import pandas as pd


def save_parquet(df: pd.DataFrame, file_path: str | Path) -> Path:
    """Saves a DataFrame to Parquet with directory creation."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(str(path), index=False)
    return path


def load_parquet(file_path: str | Path) -> pd.DataFrame:
    """Loads a DataFrame from Parquet."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path.resolve()}")
    return pd.read_parquet(str(path))


def save_joblib(obj: Any, file_path: str | Path) -> Path:
    """Saves an arbitrary Python object using Joblib."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, str(path))
    return path


def load_joblib(file_path: str | Path) -> Any:
    """Loads an object using Joblib."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path.resolve()}")
    return joblib.load(str(path))


def save_json(data: dict, file_path: str | Path) -> Path:
    """Saves a dictionary to JSON."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def load_json(file_path: str | Path) -> dict:
    """Loads a JSON file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path.resolve()}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

