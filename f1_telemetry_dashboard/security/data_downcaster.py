"""
Memory optimization utilities for downcasting pandas DataFrames.
Reduces memory consumption in RAM (float64 -> float32, int64 -> int16/int32, category).
Compatible with Pandas 2/3 and NumPy 2, safe against unhashable nested types (lists, dicts).
"""

from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd


def downcast_dataframe(df: pd.DataFrame, verbose: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Downcasts numeric and string columns of a pandas DataFrame in-place
    to minimize RAM footprint.

    Rules:
    - float64 -> float32
    - int64 -> int16 or int32 based on min/max range
    - low-cardinality strings/objects (< 50% unique values) -> category
    - unhashable nested structures (lists, dicts) are safely skipped
    """
    if df is None or df.empty:
        return df, {"initial_mb": 0.0, "final_mb": 0.0, "reduction_pct": 0.0}

    initial_mem = df.memory_usage(deep=True).sum() / (1024 * 1024)

    for col in df.columns:
        # Floating point downcasting using pandas API (NumPy 2 / Pandas 3 safe)
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="float")

        # Integer downcasting
        elif pd.api.types.is_integer_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="integer")

        # Object / string downcasting to category if low cardinality
        elif pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            try:
                num_unique = df[col].nunique()
                num_total = len(df[col])
                if num_total > 0 and (num_unique / num_total < 0.5 or num_unique < 50):
                    df[col] = df[col].astype("category")
            except (TypeError, ValueError):
                # Column contains unhashable objects (e.g. lists, dicts); skip categorization
                pass

    final_mem = df.memory_usage(deep=True).sum() / (1024 * 1024)
    reduction = ((initial_mem - final_mem) / initial_mem * 100.0) if initial_mem > 0 else 0.0

    stats = {
        "initial_mb": round(initial_mem, 3),
        "final_mb": round(final_mem, 3),
        "reduction_pct": round(reduction, 1),
    }

    return df, stats
