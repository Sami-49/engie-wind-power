"""
Configuration file for ENGIE wind power prediction project.
Controls all hyperparameters, paths, and model settings.
"""

import os
from typing import List, Optional


# Project Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_PATH = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED_PATH = os.path.join(PROJECT_ROOT, "data", "processed")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "results")
MODELS_PATH = os.path.join(PROJECT_ROOT, "models")

# Input files
X_CSV_FILE = os.path.join(DATA_RAW_PATH, "engie_X.csv")
Y_CSV_FILE = os.path.join(DATA_RAW_PATH, "engie_Y.csv")

# Data Configuration
CSV_SEPARATOR = ";"
TURBINES = ["WT1", "WT2", "WT3", "WT4"]
TARGET_TURBINE = "WT1"  # Set to "WT1", "WT2", "WT3", "WT4" or "ALL"
# ================= RUN MODE =================

# Which turbine to run
# "WT1", "WT2", "WT3", "WT4", or "ALL"
TURBINE = TARGET_TURBINE  

# ================= EXECUTION MODE =================

# Quick test mode (recommended for first run)
TEST_MODE = True

QUICK_RUN = True
QUICK_RUN_MAX_TRAIN = 80000
QUICK_RUN_MAX_TEST = 20000

# ================= FEATURE TOGGLES =================

ADD_LAGS = False
ADD_ROLLING = False

# ================= MODEL TOGGLES ===================

USE_TABULAR_DNN = True
USE_GRU = False
USE_QUANTILE_MODEL = False
USE_AUTOENCODER = False

# Keywords to identify and drop wind speed columns 
FORBIDDEN_KEYWORDS = ["wind_speed", "windspeed", "wind speed", "ws"]

# Temporal Features Configuration
USE_CALENDAR_FEATURES = True
USE_LAG_FEATURES = True
USE_ROLLING_FEATURES = True

# Lag steps to generate
LAG_STEPS = [1, 2, 3, 6, 12]

# Rolling window sizes
ROLLING_WINDOWS = [3, 6, 12]

# Sequence Configuration (for DL models)
SEQ_LEN = 12  # Number of timesteps in a sequence (~2 hours at 10-min resolution)
BATCH_SIZE = 32

# Train/Val/Test Split
# Proportions for chronological split
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2

# Preprocessing
# Imputation strategy
IMPUTATION_METHOD = "median"  # "median" or "mean"

# Scaling strategy
SCALING_METHOD = "standard"  # "standard" or "minmax"

# Baseline Models Configuration
BASELINE_MODELS = {
    "ridge": {"alpha": 1.0},
    "rf": {"n_estimators": 100, "max_depth": 15, "random_state": 42},
    "gb": {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1, "random_state": 42},
    "xgb": {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.1, "random_state": 42},
}

# Deep Learning Models Configuration

# Tabular DNN
TABULAR_DNN_CONFIG = {
    "hidden_dims": [256, 128, 64],
    "dropout_rate": 0.3,
    "learning_rate": 0.001,
    "epochs": 100,
    "early_stopping_patience": 10,
    "reduce_lr_patience": 5,
    "reduce_lr_factor": 0.5,
}

# GRU Sequential Model
GRU_CONFIG = {
    "gru_units_1": 128,
    "gru_units_2": 64,
    "dropout_rate": 0.3,
    "dense_units": 64,
    "learning_rate": 0.001,
    "epochs": 100,
    "early_stopping_patience": 10,
    "reduce_lr_patience": 5,
    "reduce_lr_factor": 0.5,
}

# Quantile DNN
QUANTILE_DNN_CONFIG = {
    "hidden_dims": [256, 128, 64],
    "dropout_rate": 0.3,
    "learning_rate": 0.001,
    "epochs": 100,
    "early_stopping_patience": 10,
    "reduce_lr_patience": 5,
    "reduce_lr_factor": 0.5,
    "quantiles": [0.1, 0.5, 0.9],  
}

# Autoencoder
AUTOENCODER_CONFIG = {
    "encoding_dim": 32,
    "hidden_dims": [128, 64],
    "dropout_rate": 0.2,
    "learning_rate": 0.001,
    "epochs": 50,
    "early_stopping_patience": 5,
    "batch_size": 32,
}
# ================= ADAPT PARAMETERS FOR TEST MODE =================

if TEST_MODE:
    TABULAR_DNN_CONFIG["epochs"] = 3
    GRU_CONFIG["epochs"] = 3
    QUANTILE_DNN_CONFIG["epochs"] = 3
    AUTOENCODER_CONFIG["epochs"] = 3
    BATCH_SIZE = 256
else:
    BATCH_SIZE = 32

# Backtesting Configuration
N_BACKTESTING_FOLDS = 3  
MIN_TRAIN_SIZE = 1000  

# Evaluation & Metrics
POWER_REGIMES = {
    "low": 0.33,  # q33
    "mid": 0.67,  # q67
    "high": 1.0,  # q100
}


# Random Seeds

RANDOM_SEED = 42
TF_SEED = 42

# Logging & Output

VERBOSE = True
SAVE_MODELS = True
SAVE_METRICS = True
SAVE_PLOTS = True

# Functions to get result paths

def get_turbine_results_dir(turbine: str) -> str:
    """Get the results directory for a specific turbine."""
    return os.path.join(RESULTS_PATH, turbine)


def get_model_path(turbine: str, model_name: str) -> str:
    """Get the path to save a model.

    Models are saved under `models/<turbine>/` to separate them from `results/`.
    """
    turbine_models_dir = os.path.join(MODELS_PATH, turbine)
    os.makedirs(turbine_models_dir, exist_ok=True)
    ext = ".keras" if "gru" in model_name or "dnn" in model_name or "quantile" in model_name or "autoencoder" in model_name else ".pkl"
    return os.path.join(turbine_models_dir, f"{model_name}{ext}")


def get_metrics_path(turbine: str, model_name: str) -> str:
    """Get the path to save metrics."""
    turbine_dir = get_turbine_results_dir(turbine)
    os.makedirs(turbine_dir, exist_ok=True)
    return os.path.join(turbine_dir, f"{model_name}_metrics.json")


def get_plot_path(turbine: str, plot_name: str) -> str:
    """Get the path to save a plot."""
    turbine_dir = get_turbine_results_dir(turbine)
    os.makedirs(turbine_dir, exist_ok=True)
    return os.path.join(turbine_dir, f"{plot_name}.png")


def get_run_info_path(turbine: str) -> str:
    """Get the path to save run info."""
    turbine_dir = get_turbine_results_dir(turbine)
    os.makedirs(turbine_dir, exist_ok=True)
    return os.path.join(turbine_dir, "run_info.json")
