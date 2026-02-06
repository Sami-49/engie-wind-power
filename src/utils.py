import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def setup_logging(verbose: bool = True) -> logging.Logger:

    log_level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


logger = setup_logging()


def save_json(data: Dict[str, Any], filepath: str) -> None:

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, default=str)
    logger.info(f"Saved JSON to {filepath}")


def load_json(filepath: str) -> Dict[str, Any]:
    with open(filepath, "r") as f:
        data = json.load(f)
    logger.info(f"Loaded JSON from {filepath}")
    return data


def save_dataframe(df: pd.DataFrame, filepath: str, index: bool = False) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=index, sep=";")
    logger.info(f"Saved DataFrame to {filepath}")


def drop_forbidden_features(df: pd.DataFrame, forbidden_keywords: List[str]) -> tuple:
    dropped = []
    for col in df.columns:
        col_lower = col.lower()
        if any(keyword.lower() in col_lower for keyword in forbidden_keywords):
            dropped.append(col)
    
    df_clean = df.drop(columns=dropped)
    if dropped:
        logger.info(f"Dropped {len(dropped)} forbidden columns: {dropped}")
    return df_clean, dropped


def get_numeric_columns(df: pd.DataFrame, exclude: List[str] = None) -> List[str]:
    if exclude is None:
        exclude = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [col for col in numeric_cols if col not in exclude]


def filter_by_turbine(df: pd.DataFrame, turbine: str, turbine_col: str = "MAC_CODE") -> pd.DataFrame:
    if turbine == "ALL":
        logger.info("Using all turbines")
        return df
    else:
        n_before = len(df)
        df_filtered = df[df[turbine_col] == turbine].copy()
        logger.info(f"Filtered to turbine {turbine}: {len(df_filtered)} rows (was {n_before})")
        return df_filtered


def chronological_split(
    df: pd.DataFrame,
    time_col: str,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> tuple:
    n = len(df)
    train_size = int(n * train_ratio)
    val_size = int(n * val_ratio)
    
    train_df = df.iloc[:train_size].copy()
    val_df = df.iloc[train_size : train_size + val_size].copy()
    test_df = df.iloc[train_size + val_size :].copy()
    
    logger.info(
        f"Chronological split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )
    return train_df, val_df, test_df


def check_data_leakage_time_based_split(
    train_dates: pd.Series, val_dates: pd.Series, test_dates: pd.Series
) -> bool:
    train_max = train_dates.max()
    val_min = val_dates.min()
    val_max = val_dates.max()
    test_min = test_dates.min()
    
    is_valid = (train_max <= val_min) and (val_max <= test_min)
    if not is_valid:
        logger.warning("⚠️ Potential time-based data leakage detected!")
    else:
        logger.info("✓ Time-based split is chronologically valid")
    
    return is_valid


def validate_required_columns(df: pd.DataFrame, required_cols: List[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    logger.info(f"✓ All required columns present: {required_cols}")


def print_run_summary(
    turbine: str,
    n_rows: int,
    n_features: int,
    dropped_wind_cols: List[str],
    config_snapshot: Dict[str, Any],
) -> None:
    print("\n" + "=" * 80)
    print(f"RUN SUMMARY - TURBINE: {turbine}")
    print("=" * 80)
    print(f"Total rows (after filtering): {n_rows}")
    print(f"Total features (after forbidden drops): {n_features}")
    print(f"Dropped wind speed columns: {len(dropped_wind_cols)}")
    if dropped_wind_cols:
        for col in dropped_wind_cols:
            print(f"  - {col}")
    print("\nKey config:")
    for key in ["SEQ_LEN", "TARGET_TURBINE", "TRAIN_RATIO", "VAL_RATIO", "TEST_RATIO"]:
        if key in config_snapshot:
            print(f"  {key}: {config_snapshot[key]}")
    print("=" * 80 + "\n")
