"""
CSV Parser for Headphone Measurements
Supports multiple AutoEq formats, REW exports, and headerless CSV/TSV data.
"""

import re
import numpy as np
import pandas as pd


def load_measurement(path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Robustly load measurement CSV/TXT file.
    
    Supported formats:
    - AutoEq standard: frequency,raw
    - Frequency,dB / Hz,SPL / freq,db
    - REW export (.txt with comments starting with * or #)
    - Headerless 2-column data
    
    Returns:
        frequency: np.ndarray (float, sorted, unique)
        raw_db: np.ndarray (float)
    """
    # Read ignoring lines starting with comments (# or *)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith(("#", "*"))]

    if not lines:
        raise ValueError(f"Empty data in {path}")

    # Detect delimiter: comma, tab, or whitespace
    first_line = lines[0]
    if "," in first_line:
        sep = ","
    elif "\t" in first_line:
        sep = r"\t"
    else:
        sep = r"\s+"

    # Try reading with pandas
    from io import StringIO
    raw_text = "\n".join(lines)
    df = pd.read_csv(StringIO(raw_text), sep=sep, engine="python")

    # Check if first row is header or data
    col_names = [str(c).lower().strip() for c in df.columns]
    
    freq_col = None
    db_col = None

    for i, col in enumerate(col_names):
        if any(k in col for k in ["freq", "hz"]):
            freq_col = df.columns[i]
        elif any(k in col for k in ["raw", "db", "spl", "gain", "amplitude", "target", "source"]):
            db_col = df.columns[i]

    # If headers not identified by name, check if columns are 2 numeric columns
    if freq_col is None or db_col is None:
        if len(df.columns) >= 2:
            # Check if header itself was numeric data
            try:
                float(df.columns[0])
                float(df.columns[1])
                # Re-read without header
                df = pd.read_csv(StringIO(raw_text), sep=sep, header=None, engine="python")
                freq_col = df.columns[0]
                db_col = df.columns[1]
            except ValueError:
                freq_col = df.columns[0]
                db_col = df.columns[1]
        else:
            raise ValueError(f"Could not parse 2 columns (frequency, dB) from {path}")

    frequency = pd.to_numeric(df[freq_col], errors="coerce").to_numpy(dtype=float)
    raw_db = pd.to_numeric(df[db_col], errors="coerce").to_numpy(dtype=float)

    # Filter out NaNs
    valid = ~(np.isnan(frequency) | np.isnan(raw_db))
    frequency = frequency[valid]
    raw_db = raw_db[valid]

    if len(frequency) == 0:
        raise ValueError(f"No valid numeric data in {path}")

    # Ensure sorted by frequency and deduplicated
    sort_idx = np.argsort(frequency)
    frequency = frequency[sort_idx]
    raw_db = raw_db[sort_idx]

    unique_freq, unique_indices = np.unique(frequency, return_index=True)
    return unique_freq, raw_db[unique_indices]
