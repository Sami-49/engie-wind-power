import logging
from typing import Optional, Tuple

import pandas as pd

from . import utils
from config import CSV_SEPARATOR, FORBIDDEN_KEYWORDS, TURBINES, X_CSV_FILE, Y_CSV_FILE


logger = logging.getLogger(__name__)


def load_x_data(filepath: str) -> pd.DataFrame:
    
    logger.info(f"Loading X data from {filepath}")
    df = pd.read_csv(filepath, sep=CSV_SEPARATOR)
    logger.info(f"Loaded X: {df.shape[0]} rows, {df.shape[1]} columns")
    logger.info(f"Columns: {df.columns.tolist()[:10]}...")  # First 10 columns
    return df


def load_y_data(filepath: str) -> pd.DataFrame:
    
    logger.info(f"Loading Y data from {filepath}")
    df = pd.read_csv(filepath, sep=CSV_SEPARATOR)
    logger.info(f"Loaded Y: {df.shape[0]} rows, {df.shape[1]} columns")
    logger.info(f"Columns: {df.columns.tolist()}")
    return df


def validate_y_data(df: pd.DataFrame) -> None:
    
    if "TARGET" not in df.columns:
        raise ValueError("Y data must contain 'TARGET' column")
    
    if not pd.api.types.is_numeric_dtype(df["TARGET"]):
        logger.warning("TARGET column is not numeric, attempting conversion...")
        df["TARGET"] = pd.to_numeric(df["TARGET"], errors="coerce")
        initial_nulls = df["TARGET"].isna().sum()
        if initial_nulls > 0:
            logger.warning(f"Conversion resulted in {initial_nulls} NaNs in TARGET")
    
    logger.info(f"✓ TARGET column validated: {df['TARGET'].dtype}")


def validate_turbine_codes(df: pd.DataFrame, turbine_col: str = "MAC_CODE") -> None:
   
    if turbine_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{turbine_col}' column")
    
    unique_turbines = df[turbine_col].unique()
    unexpected = [t for t in unique_turbines if t not in TURBINES]
    
    if unexpected:
        logger.warning(f"Unexpected turbine codes found: {unexpected}")
        logger.warning(f"Expected codes: {TURBINES}")
    else:
        logger.info(f"✓ All turbine codes valid: {sorted(unique_turbines)}")


def parse_datetime_column(df: pd.DataFrame, dt_col: str = "Date_time") -> pd.DataFrame:
    
    if dt_col not in df.columns:
        logger.warning(f"Column '{dt_col}' not found, skipping datetime parsing")
        return df
    
    df = df.copy()
    initial_rows = len(df)
    
    df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
    
    invalid_mask = df[dt_col].isna()
    n_invalid = invalid_mask.sum()
    
    if n_invalid > 0:
        logger.warning(f"Found {n_invalid} rows with invalid datetime, dropping them...")
        df = df[~invalid_mask].copy()
    
    logger.info(f"DateTime parsing: {initial_rows} -> {len(df)} rows (dropped {n_invalid})")
    logger.info(f"Date range: {df[dt_col].min()} to {df[dt_col].max()}")
    
    return df


def merge_x_y(df_x: pd.DataFrame, df_y: pd.DataFrame, on: str = "ID") -> pd.DataFrame:
    
    for df_name, df in [("X", df_x), ("Y", df_y)]:
        if on not in df.columns:
            raise ValueError(f"{df_name} data must contain '{on}' column for merging")
    
    initial_x_len = len(df_x)
    initial_y_len = len(df_y)
    
    df_merged = pd.merge(df_x, df_y, on=on, how="inner")
    
    logger.info(
        f"Merged X and Y on '{on}': {initial_x_len} + {initial_y_len} -> {len(df_merged)} rows"
    )
    
    if len(df_merged) == 0:
        raise ValueError("Merge resulted in empty DataFrame (no matching IDs)")
    
    return df_merged


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    
    metadata = {}
    
    df = parse_datetime_column(df, "Date_time")
    metadata["rows_after_datetime_parse"] = len(df)
    
    validate_y_data(df)
    
    validate_turbine_codes(df, "MAC_CODE")
    
    df, dropped_wind_cols = utils.drop_forbidden_features(df, FORBIDDEN_KEYWORDS)
    metadata["dropped_wind_speed_columns"] = dropped_wind_cols
    metadata["rows_after_forbidden_drops"] = len(df)
    
    if "Date_time" in df.columns:
        df = df.sort_values("Date_time").reset_index(drop=True)
    
    logger.info(f"✓ Data cleaning complete: {len(df)} rows, {df.shape[1]} columns")
    
    return df, metadata


def load_and_merge_data(
    x_filepath: str = X_CSV_FILE,
    y_filepath: str = Y_CSV_FILE,
) -> Tuple[pd.DataFrame, dict]:
    
    df_x = load_x_data(x_filepath)
    df_y = load_y_data(y_filepath)
   
    validate_y_data(df_y)
    
    df_merged = merge_x_y(df_x, df_y, on="ID")
    
    df_clean, metadata = clean_data(df_merged)
    
    return df_clean, metadata
