import logging
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


def plot_predictions_vs_true(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Predictions vs True Values",
    filepath: Optional[str] = None,
) -> None:
   
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(y_true, y_pred, alpha=0.5, s=10)
    
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect Prediction")
    
    ax.set_xlabel("True Values")
    ax.set_ylabel("Predicted Values")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if filepath:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        logger.info(f"Saved plot to {filepath}")
    else:
        plt.show()
    plt.close()


def plot_error_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Error Distribution",
    filepath: Optional[str] = None,
) -> None:
    
    errors = y_true - y_pred
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(errors, bins=30, edgecolor="black", alpha=0.7)
    ax.axvline(np.mean(errors), color="r", linestyle="--", linewidth=2, label=f"Mean: {np.mean(errors):.2f}")
    ax.axvline(np.median(errors), color="g", linestyle="--", linewidth=2, label=f"Median: {np.median(errors):.2f}")
    ax.axvline(0, color="black", linestyle="-", linewidth=1)
    
    ax.set_xlabel("Prediction Error (True - Predicted)")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if filepath:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        logger.info(f"Saved plot to {filepath}")
    else:
        plt.show()
    plt.close()


def plot_learning_curves(
    history: dict,
    title: str = "Learning Curves",
    filepath: Optional[str] = None,
) -> None:
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epochs = range(1, len(history.get("loss", [])) + 1)
    ax.plot(epochs, history.get("loss", []), "b-", label="Training Loss", marker="o", markersize=3)
    ax.plot(epochs, history.get("val_loss", []), "r-", label="Validation Loss", marker="s", markersize=3)
    
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if filepath:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        logger.info(f"Saved plot to {filepath}")
    else:
        plt.show()
    plt.close()


def plot_drift_over_time(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    time_index: np.ndarray = None,
    window_size: int = 50,
    title: str = "Cumulative Drift Over Time",
    filepath: Optional[str] = None,
) -> None:
    
    errors = y_pred - y_true
    rolling_bias = pd.Series(errors).rolling(window=window_size, center=True).mean()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if time_index is None:
        time_index = np.arange(len(errors))
    
    ax.plot(time_index, rolling_bias, linewidth=2, label=f"Rolling Bias (window={window_size})")
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.fill_between(time_index, rolling_bias, 0, alpha=0.3)
    
    ax.set_xlabel("Time (Sample Index)")
    ax.set_ylabel("Bias (Pred - True)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if filepath:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        logger.info(f"Saved plot to {filepath}")
    else:
        plt.show()
    plt.close()


def plot_regime_wise_mae(
    regime_mae: Dict[str, float],
    title: str = "MAE by Power Regime",
    filepath: Optional[str] = None,
) -> None:
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    regimes = list(regime_mae.keys())
    values = list(regime_mae.values())
    colors = ["green", "orange", "red"][:len(regimes)]
    
    bars = ax.bar(regimes, values, color=colors, alpha=0.7, edgecolor="black")
    
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.2f}",
            ha="center",
            va="bottom",
        )
    
    ax.set_ylabel("MAE")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis="y")
    
    if filepath:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        logger.info(f"Saved plot to {filepath}")
    else:
        plt.show()
    plt.close()


def plot_anomaly_scores(
    anomaly_scores: np.ndarray,
    title: str = "Anomaly Score Distribution",
    filepath: Optional[str] = None,
) -> None:
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.hist(anomaly_scores, bins=50, edgecolor="black", alpha=0.7)
    
    p95 = np.percentile(anomaly_scores, 95)
    ax.axvline(p95, color="red", linestyle="--", linewidth=2, label=f"95th percentile: {p95:.3f}")
    ax.axvline(np.median(anomaly_scores), color="green", linestyle="--", linewidth=2, label=f"Median: {np.median(anomaly_scores):.3f}")
    
    ax.set_xlabel("Reconstruction Error (Anomaly Score)")
    ax.set_ylabel("Frequency")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if filepath:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        logger.info(f"Saved plot to {filepath}")
    else:
        plt.show()
    plt.close()


def plot_quantile_predictions(
    y_true: np.ndarray,
    q10: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    time_index: np.ndarray = None,
    sample_size: int = 500,
    title: str = "Quantile Predictions with Uncertainty",
    filepath: Optional[str] = None,
) -> None:
   
    if len(y_true) > sample_size:
        indices = np.random.choice(len(y_true), sample_size, replace=False)
        indices = np.sort(indices)
    else:
        indices = np.arange(len(y_true))
    
    y_true_sample = y_true[indices]
    q10_sample = q10[indices]
    q50_sample = q50[indices]
    q90_sample = q90[indices]
    
    if time_index is None:
        time_index = np.arange(len(y_true_sample))
    else:
        time_index = time_index[indices]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    ax.scatter(time_index, y_true_sample, label="True Values", s=10, alpha=0.6, color="black")
    ax.plot(time_index, q50_sample, label="q50 (Median)", color="blue", linewidth=2)
    ax.fill_between(time_index, q10_sample, q90_sample, alpha=0.3, color="blue", label="q10-q90 Interval")
    
    ax.set_xlabel("Time (Sample Index)")
    ax.set_ylabel("Active Power")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if filepath:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        logger.info(f"Saved plot to {filepath}")
    else:
        plt.show()
    plt.close()


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    metric: str = "mae",
    title: str = "Model Comparison",
    filepath: Optional[str] = None,
) -> None:
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = []
    values = []
    for model_name, metrics in results.items():
        if metric in metrics:
            models.append(model_name)
            values.append(metrics[metric])
    
    bars = ax.bar(models, values, color=sns.color_palette("husl", len(models)), alpha=0.8, edgecolor="black")
    
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.3f}",
            ha="center",
            va="bottom",
        )
    
    ax.set_ylabel(metric.upper())
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis="y")
    plt.xticks(rotation=45, ha="right")
    
    if filepath:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        logger.info(f"Saved plot to {filepath}")
    else:
        plt.show()
    plt.close()
