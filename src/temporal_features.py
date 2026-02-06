import logging
from typing import List

import pandas as pd

from config import LAG_STEPS, ROLLING_WINDOWS, USE_CALENDAR_FEATURES, USE_LAG_FEATURES, USE_ROLLING_FEATURES

logger = logging.getLogger(__name__)


def add_calendar_features(df: pd.DataFrame, time_col: str = "Date_time") -> pd.DataFrame:
    
    if time_col not in df.columns:
        logger.warning(f"Column '{time_col}' not found, skipping calendar features")
        return df
    
    df = df.copy()
    
    df["hour"] = df[time_col].dt.hour
    df["dayofweek"] = df[time_col].dt.dayofweek
    df["month"] = df[time_col].dt.month
    
    logger.info("✓ Added calendar features: hour, dayofweek, month")
    
    return df


def add_lag_features(
    df: pd.DataFrame,
    lag_steps: List[int],
    group_col: str = "MAC_CODE",
    exclude_cols: List[str] = None,
) -> pd.DataFrame:
    
    if exclude_cols is None:
        exclude_cols = ["ID", "MAC_CODE", "Date_time", "TARGET", "hour", "dayofweek", "month"]
    
    df = df.copy()
    cols_to_lag = [col for col in df.columns if col not in exclude_cols and df[col].dtype in ["float64", "int64"]]
    
    initial_rows = len(df)
    
    for lag in lag_steps:
        for col in cols_to_lag:
            lag_col_name = f"{col}_lag{lag}"
            df[lag_col_name] = df.groupby(group_col)[col].shift(lag)
    
    logger.info(f"✓ Added {len(lag_steps)} lag steps for {len(cols_to_lag)} features per turbine")
    
    return df


def add_rolling_features(
    df: pd.DataFrame,
    windows: List[int],
    group_col: str = "MAC_CODE",
    exclude_cols: List[str] = None,
) -> pd.DataFrame:
   
    if exclude_cols is None:
        exclude_cols = ["ID", "MAC_CODE", "Date_time", "TARGET", "hour", "dayofweek", "month"]
    
    df = df.copy()
    cols_to_roll = [col for col in df.columns if col not in exclude_cols and df[col].dtype in ["float64", "int64"]]
    
    for window in windows:
        for col in cols_to_roll:
          
            mean_col_name = f"{col}_rolling_mean_{window}"
            df[mean_col_name] = df.groupby(group_col)[col].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            
            std_col_name = f"{col}_rolling_std_{window}"
            df[std_col_name] = df.groupby(group_col)[col].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )
    
    logger.info(f"✓ Added rolling mean and std for {len(windows)} window sizes")
    
    return df


def remove_feature_nans(df: pd.DataFrame, subset: List[str] = None) -> pd.DataFrame:
    
    df = df.copy()
    initial_rows = len(df)
    
    if subset is None:       
        df = df.dropna()
    else:
        df = df.dropna(subset=subset)
    
    n_dropped = initial_rows - len(df)
    logger.info(f"Removed {n_dropped} rows with NaNs in engineered features")
    
    return df


def engineer_temporal_features(
    df: pd.DataFrame,
    use_calendar: bool = True,
    use_lags: bool = True,
    use_rolling: bool = True,
    lag_steps: List[int] = None,
    rolling_windows: List[int] = None,
    group_col: str = "MAC_CODE",
) -> pd.DataFrame:
    df = df.copy()
    
    logger.info("Starting temporal feature engineering...")
    
    if use_calendar:
        df = add_calendar_features(df)
    
    if use_lags:
        if lag_steps is None:
            lag_steps = LAG_STEPS
        df = add_lag_features(df, lag_steps, group_col=group_col)
    
    if use_rolling:
        if rolling_windows is None:
            rolling_windows = ROLLING_WINDOWS
        df = add_rolling_features(df, rolling_windows, group_col=group_col)

    df = remove_feature_nans(df)
    
    logger.info(f"✓ Feature engineering complete: {len(df)} rows, {df.shape[1]} columns")
    
    return df
