import json
import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

from . import metrics_plus, backtesting, plotting

logger = logging.getLogger(__name__)


class ModelEvaluator:
    
    def __init__(self, turbine: str, results_dir: str, verbose: bool = True):
        self.turbine = turbine
        self.results_dir = results_dir
        self.verbose = verbose
    
    def evaluate_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str,
        regime_quantiles: Dict[str, float] = None,
        compute_history: Dict = None,
    ) -> Dict:
        metrics = {}
        std_metrics = metrics_plus.compute_standard_metrics(y_true, y_pred)
        metrics.update(std_metrics)
        
        if regime_quantiles:
            regime_mae = metrics_plus.compute_mae_by_regime(y_true, y_pred, regime_quantiles)
            metrics["regime_wise_mae"] = regime_mae
        
        metrics = metrics_plus.format_metrics_for_output(metrics)
        
        logger.info(f"\n{model_name} Results for {self.turbine}:")
        logger.info(f"  MAE: {metrics['mae']:.4f}")
        logger.info(f"  RMSE: {metrics['rmse']:.4f}")
        logger.info(f"  R²: {metrics['r2']:.4f}")
        
        return metrics
    
    def evaluate_quantile_predictions(
        self,
        y_true: np.ndarray,
        q_dict: Dict[str, np.ndarray],
        model_name: str = "quantile",
        quantiles: list = None,
    ) -> Dict:
        if quantiles is None:
            quantiles = [0.1, 0.5, 0.9]
        
        metrics = metrics_plus.compute_quantile_metrics(y_true, q_dict, quantiles)
        metrics = metrics_plus.format_metrics_for_output(metrics)
        
        logger.info(f"\n{model_name} Results for {self.turbine}:")
        logger.info(f"  Interval Coverage: {metrics.get('interval_coverage', np.nan):.4f}")
        logger.info(f"  Interval Width: {metrics.get('interval_width', np.nan):.4f}")
        
        return metrics
    
    def evaluate_anomaly_scores(
        self,
        anomaly_scores: np.ndarray,
        model_name: str = "autoencoder",
    ) -> Dict:
        metrics = metrics_plus.compute_anomaly_score_metrics(anomaly_scores)
        metrics = metrics_plus.format_metrics_for_output(metrics)
        
        logger.info(f"\n{model_name} Anomaly Scores for {self.turbine}:")
        logger.info(f"  Mean: {metrics['anomaly_score_mean']:.4f}")
        logger.info(f"  Std: {metrics['anomaly_score_std']:.4f}")
        logger.info(f"  95th percentile: {metrics['anomaly_score_p95']:.4f}")
        
        return metrics
    
    def save_metrics(self, metrics: Dict, model_name: str, filepath: str) -> None:
        with open(filepath, "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Saved metrics to {filepath}")
    
    def save_run_info(
        self,
        data_shape: tuple,
        features: int,
        dropped_cols: list,
        config: Dict,
        filepath: str,
    ) -> None:
        run_info = {
            "turbine": self.turbine,
            "data_rows": data_shape[0],
            "data_cols": data_shape[1],
            "num_features": features,
            "num_dropped_wind_cols": len(dropped_cols),
            "dropped_wind_cols": dropped_cols,
            "config_snapshot": {
                "seq_len": config.get("SEQ_LEN"),
                "lag_steps": config.get("LAG_STEPS"),
                "rolling_windows": config.get("ROLLING_WINDOWS"),
                "train_ratio": config.get("TRAIN_RATIO"),
                "val_ratio": config.get("VAL_RATIO"),
                "test_ratio": config.get("TEST_RATIO"),
                "imputation": config.get("IMPUTATION_METHOD"),
                "scaling": config.get("SCALING_METHOD"),
            },
        }
        with open(filepath, "w") as f:
            json.dump(run_info, f, indent=2)
        logger.info(f"Saved run info to {filepath}")
