"""
Advanced metrics for model evaluation.
Includes standard metrics (MAE, RMSE, R2) and advanced metrics (regime-wise, drift, etc).
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error

logger = logging.getLogger(__name__)


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return mean_absolute_error(y_true, y_pred)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.sqrt(mean_squared_error(y_true, y_pred))


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return r2_score(y_true, y_pred)


def compute_medae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return median_absolute_error(y_true, y_pred)


def compute_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:

    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    diff = np.abs(y_true - y_pred) / denominator
    
    diff = np.where(denominator == 0, 0, diff)
    return 100 * np.mean(diff)


def compute_drift_final(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean(y_pred - y_true)


def compute_mae_by_regime(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    regime_quantiles: Dict[str, float],
) -> Dict[str, float]:

    regimes = {}
    sorted_regimes = sorted(regime_quantiles.items(), key=lambda x: x[1])
    
    prev_quantile = 0
    for regime_name, quantile in sorted_regimes:
        q_val = np.quantile(y_true, quantile)
        
        if regime_name == sorted_regimes[0][0]:
            mask = y_true <= q_val
        elif regime_name == sorted_regimes[-1][0]:
            mask = y_true > prev_q_val
        else:
            prev_q_val_calc = np.quantile(y_true, prev_quantile)
            mask = (y_true > prev_q_val_calc) & (y_true <= q_val)
        
        if np.sum(mask) > 0:
            regimes[regime_name] = mean_absolute_error(y_true[mask], y_pred[mask])
        else:
            regimes[regime_name] = np.nan
        
        prev_q_val = q_val
    
    return regimes


def compute_pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    errors = y_true - y_pred
    loss = np.where(errors < 0, (quantile - 1) * errors, quantile * errors)
    return np.mean(loss)


def compute_interval_coverage(
    y_true: np.ndarray,
    q_lower: np.ndarray,
    q_upper: np.ndarray,
) -> float:
    
    coverage = np.sum((y_true >= q_lower) & (y_true <= q_upper)) / len(y_true)
    return coverage


def compute_interval_width(q_lower: np.ndarray, q_upper: np.ndarray) -> float:
    return np.mean(q_upper - q_lower)


def compute_standard_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": compute_mae(y_true, y_pred),
        "rmse": compute_rmse(y_true, y_pred),
        "r2": compute_r2(y_true, y_pred),
        "medae": compute_medae(y_true, y_pred),
        "smape": compute_smape(y_true, y_pred),
        "drift_final": compute_drift_final(y_true, y_pred),
    }


def compute_quantile_metrics(
    y_true: np.ndarray,
    q_dict: Dict[str, np.ndarray],  
    quantiles: list = None,
) -> Dict[str, float]:
    if quantiles is None:
        quantiles = [0.1, 0.5, 0.9]
    
    metrics = {}
    
    for q, q_name in zip(quantiles, ["q10", "q50", "q90"]):
        if q_name in q_dict:
            metrics[f"pinball_loss_{q_name}"] = compute_pinball_loss(y_true, q_dict[q_name], q)
    
    if "q10" in q_dict and "q90" in q_dict:
        metrics["interval_coverage"] = compute_interval_coverage(y_true, q_dict["q10"], q_dict["q90"])
        metrics["interval_width"] = compute_interval_width(q_dict["q10"], q_dict["q90"])
    
    if "q50" in q_dict:
        metrics["mae_q50"] = compute_mae(y_true, q_dict["q50"])
    
    return metrics


def compute_anomaly_score_metrics(anomaly_scores: np.ndarray) -> Dict[str, float]:
    return {
        "anomaly_score_mean": np.mean(anomaly_scores),
        "anomaly_score_std": np.std(anomaly_scores),
        "anomaly_score_min": np.min(anomaly_scores),
        "anomaly_score_max": np.max(anomaly_scores),
        "anomaly_score_median": np.median(anomaly_scores),
        "anomaly_score_p95": np.percentile(anomaly_scores, 95),
    }


def format_metrics_for_output(metrics: Dict[str, float], decimals: int = 4) -> Dict[str, float]:
    return {k: float(round(v, decimals)) if isinstance(v, (float, np.floating)) else v 
            for k, v in metrics.items()}
