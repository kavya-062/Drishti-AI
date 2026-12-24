"""Lightweight CSV audit-trail storage helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd


def append_csv_record(path: str | Path, record: Mapping[str, Any]) -> Path:
    """Append one record to a CSV file while preserving header order."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([dict(record)])
    file_path_exists = file_path.exists() and file_path.stat().st_size > 0
    df.to_csv(
        file_path,
        mode="a",
        header=not file_path_exists,
        index=False,
        encoding="utf-8",
    )
    return file_path


def read_csv_history(path: str | Path, limit: int = 50) -> pd.DataFrame:
    """Read the most recent rows from a persisted CSV log, or an empty DataFrame."""
    file_path = Path(path)
    if not file_path.exists() or file_path.stat().st_size == 0:
        return pd.DataFrame()
    df = pd.read_csv(file_path, encoding="utf-8")
    if limit > 0:
        return df.tail(limit).reset_index(drop=True)
    return df
