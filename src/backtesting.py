import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import metrics_plus

logger = logging.getLogger(__name__)


class WalkForwardValidator:
    
    def __init__(
        self,
        n_splits: int = 3,
        min_train_size: int = 1000,
        test_size: Optional[int] = None,
    ):
       
        self.n_splits = n_splits
        self.min_train_size = min_train_size
        self.test_size = test_size
    
    def split(self, df: pd.DataFrame, time_col: str = "Date_time") -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        n = len(df)
        
        if self.test_size is None:
            total_movable = n - self.min_train_size
            test_size = max(1, total_movable // (self.n_splits + 1))
        else:
            test_size = self.test_size
        
        splits = []
        train_start = 0
        
        for fold in range(self.n_splits):
            train_end = n - (self.n_splits - fold) * test_size
            test_end = min(train_end + test_size, n)
            
            if train_end - train_start < self.min_train_size:
                logger.warning(f"Fold {fold}: train size {train_end - train_start} < min_train_size, skipping")
                continue
            
            train_df = df.iloc[train_start:train_end].copy()
            test_df = df.iloc[train_end:test_end].copy()
            
            logger.info(
                f"Fold {fold}: train={len(train_df)}, test={len(test_df)}"
            )
            
            splits.append((train_df, test_df))
        
        return splits


def run_backtesting_walk_forward(
    df: pd.DataFrame,
    train_model_fn: Callable,
    predict_fn: Callable,
    n_splits: int = 3,
    min_train_size: int = 1000,
    time_col: str = "Date_time",
    feature_cols: List[str] = None,
    target_col: str = "TARGET",
) -> Dict:
    logger.info(f"Starting walk-forward validation with {n_splits} folds...")
    
    validator = WalkForwardValidator(n_splits, min_train_size)
    splits = validator.split(df, time_col)
    
    all_fold_results = []
    
    for fold_idx, (train_df, test_df) in enumerate(splits):
        logger.info(f"\n--- Fold {fold_idx} ---")
        
        # Train model
        model = train_model_fn(train_df, feature_cols)
        
        # Predict
        y_pred = predict_fn(model, test_df, feature_cols)
        y_true = test_df[target_col].values
        
        # Compute metrics
        fold_metrics = metrics_plus.compute_standard_metrics(y_true, y_pred)
        fold_metrics["fold"] = fold_idx
        fold_metrics["n_train"] = len(train_df)
        fold_metrics["n_test"] = len(test_df)
        
        all_fold_results.append(fold_metrics)
        
        logger.info(f"Fold {fold_idx} MAE: {fold_metrics['mae']:.4f}")
    
    # Aggregate metrics
    aggregated_metrics = {}
    for metric_key in ["mae", "rmse", "r2", "medae", "smape", "drift_final"]:
        values = [r[metric_key] for r in all_fold_results if metric_key in r]
        if values:
            aggregated_metrics[f"{metric_key}_mean"] = float(np.mean(values))
            aggregated_metrics[f"{metric_key}_std"] = float(np.std(values))
    
    logger.info("\n✓ Walk-forward validation complete")
    logger.info(f"Mean MAE: {aggregated_metrics.get('mae_mean', np.nan):.4f} ± {aggregated_metrics.get('mae_std', np.nan):.4f}")
    
    return {
        "fold_results": all_fold_results,
        "aggregated_metrics": aggregated_metrics,
    }
