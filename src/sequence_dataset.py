import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def make_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "TARGET",
    group_col: str = "MAC_CODE",
    time_col: str = "Date_time",
    seq_len: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
   
    X_sequences = []
    y_targets = []
    
    for turb, turb_df in df.groupby(group_col):
        turb_df = turb_df.sort_values(time_col).reset_index(drop=True)
        
        X_turb = turb_df[feature_cols].values  
        y_turb = turb_df[target_col].values    
        
        for i in range(len(turb_df) - seq_len):
   
            X_seq = X_turb[i : i + seq_len]  
            y_val = y_turb[i + seq_len]       
            
            X_sequences.append(X_seq)
            y_targets.append(y_val)
    
    X_sequences = np.array(X_sequences, dtype=np.float32)  
    y_targets = np.array(y_targets, dtype=np.float32)       
    
    logger.info(
        f"Created {X_sequences.shape[0]} sequences of length {seq_len} "
        f"from {df.shape[0]} timesteps"
    )
    
    return X_sequences, y_targets


def split_sequences(
    X_seq: np.ndarray,
    y_seq: np.ndarray,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
   
    n = len(X_seq)
    train_size = int(n * train_ratio)
    val_size = int(n * val_ratio)
    
    X_train = X_seq[:train_size]
    y_train = y_seq[:train_size]
    
    X_val = X_seq[train_size : train_size + val_size]
    y_val = y_seq[train_size : train_size + val_size]
    
    X_test = X_seq[train_size + val_size :]
    y_test = y_seq[train_size + val_size :]
    
    logger.info(
        f"Split sequences: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def prepare_sequences_for_training(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "TARGET",
    group_col: str = "MAC_CODE",
    time_col: str = "Date_time",
    seq_len: int = 12,
) -> dict:
    
    logger.info(f"Creating sequences with length {seq_len}...")
    
    X_train, y_train = make_sequences(
        train_df, feature_cols, target_col, group_col, time_col, seq_len
    )
    X_val, y_val = make_sequences(
        val_df, feature_cols, target_col, group_col, time_col, seq_len
    )
    X_test, y_test = make_sequences(
        test_df, feature_cols, target_col, group_col, time_col, seq_len
    )
    
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }
