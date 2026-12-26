"""Utilities for plot module: error bar computation, column validation."""

from typing import Optional

import numpy as np
import pandas as pd

from lightstim.simulation.decoder_backend.config import _wilson_interval


def compute_error_bars(
    df: pd.DataFrame,
    errors_col: str = "errors",
    shots_col: str = "post_selected_shots",
    y_col: str = "logical_error_rate",
    confidence: float = 1.96,
) -> pd.DataFrame:
    """Return a copy with Wilson bounds and half-width for scored shots.

    The confidence argument is the normal critical value z. The columns
    {y_col}_low and {y_col}_high are the endpoints. The legacy {y_col}_err
    column holds half their difference. Empty denominators produce NaN.
    """
    df = df.copy()
    if errors_col not in df.columns or shots_col not in df.columns:
        return df
    bounds = np.full((len(df), 2), np.nan)
    for i, (errors, shots) in enumerate(zip(df[errors_col], df[shots_col])):
        if pd.notna(errors) and pd.notna(shots):
            interval = _wilson_interval(errors, shots, confidence)
            if interval is not None:
                bounds[i] = interval
    low, high = bounds.T
    df[f"{y_col}_low"] = low
    df[f"{y_col}_high"] = high
    df[f"{y_col}_err"] = (high - low) / 2
    return df


def add_error_bars(df: pd.DataFrame, y_col: str = "logical_error_rate") -> pd.DataFrame:
    """Add y_col_err from errors and post_selected_shots if not present."""
    if f"{y_col}_err" in df.columns:
        return df
    if "errors" in df.columns and "post_selected_shots" in df.columns:
        return compute_error_bars(df, y_col=y_col)
    return df


def sanitize_df(df: pd.DataFrame, x: str, y: str, hue: Optional[str] = None) -> pd.DataFrame:
    """Drop rows with NaN in essential columns."""
    cols = [x, y]
    if hue:
        cols.append(hue)
    return df.dropna(subset=[c for c in cols if c in df.columns])
