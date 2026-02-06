# ENGIE Wind Power Deep Learning Project - Quick Start Guide

## ✅ Project Successfully Created

All files and directories have been generated. The project is production-ready with comprehensive ML engineering best practices.

## 📋 What's Included

### Core Files
- **config.py** - Central configuration with all hyperparameters
- **main.py** - Complete end-to-end pipeline orchestrator
- **requirements.txt** - All dependencies
- **README.md** - Comprehensive documentation

### Source Modules (src/)
```
Data Processing:
  ├── data_handler.py       - Load, merge, validate X/Y CSV
  ├── temporal_features.py  - Calendar, lag, rolling features
  └── preprocessor.py       - Scaling, imputation, splitting

Deep Learning Models:
  ├── models/tabular_dnn.py     - Dense neural network
  ├── models/gru_seq.py         - GRU recurrent model
  ├── models/quantile_dnn.py    - Quantile regression for uncertainty
  └── models/autoencoder.py     - Anomaly detection

Evaluation & Visualization:
  ├── baselines.py          - Ridge, RF, GB, XGBoost
  ├── sequence_dataset.py   - Sequence creation for RNNs
  ├── metrics_plus.py       - MAE, RMSE, R2, sMAPE, drift, regime analysis
  ├── plotting.py           - Publication-quality plots
  ├── backtesting.py        - Walk-forward validation
  └── evaluator.py          - Evaluation orchestrator
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
cd engie-wind-power-project
pip install -r requirements.txt
```

### 2. Prepare Data
Place your CSV files in `data/raw/`:
- `engie_X.csv` (features; delimiter `;`)
- `engie_Y.csv` (target; delimiter `;`)

Column Requirements:
- X must have: `ID`, `MAC_CODE` (WT1-WT4), `Date_time`, sensor features
- Y must have: `ID`, `TARGET` (active power)

### 3. Configure (Optional)
Edit `config.py` to customize:
- `TARGET_TURBINE = "ALL"` → turbine selection (WT1, WT2, WT3, WT4, or ALL)
- `SEQ_LEN = 12` → sequence length for GRU
- `TRAIN_RATIO = 0.6` → train/val/test split
- Model hyperparameters

### 4. Run Pipeline
```bash
python main.py
```

Results are saved to `results/<TURBINE>/` with:
- JSON metrics
- Saved models (.keras, .pkl)
- Visualization plots (.png)

## 🎯 Key Features

### Advanced Models
✓ **Baseline**: Ridge, Random Forest, Gradient Boosting, XGBoost  
✓ **DNN**: Multi-layer dense network with dropout  
✓ **GRU**: Sequence-to-value recurrent model (captures temporal patterns)  
✓ **Quantile**: Probabilistic forecasting with uncertainty intervals (q10, q50, q90)  
✓ **Autoencoder**: Anomaly detection via reconstruction error  

### Robust Evaluation
✓ **Standard Metrics**: MAE, RMSE, R², MedAE, sMAPE  
✓ **Time-Series Metrics**: Drift (bias over time), regime-wise performance  
✓ **Uncertainty Metrics**: Pinball loss, interval coverage, interval width  
✓ **Walk-Forward Backtesting**: 3-fold expanding window validation  

### Data Quality
✓ Automatic forbidden wind-speed column detection and removal  
✓ Chronological time-based split (no temporal leakage)  
✓ Per-turbine feature engineering (independent lag/rolling)  
✓ Preprocessor fit on train only (no leakage during scaling)  

## 📊 Output Structure

```
results/ALL/
├── run_info.json               # Dataset summary
├── baseline_metrics.json       # Baseline results
├── tabular_dnn_metrics.json   # DNN performance
├── gru_metrics.json           # GRU results
├── quantile_metrics.json      # Uncertainty metrics
├── autoencoder_metrics.json   # Anomaly stats
├── backtesting_metrics.json   # Walk-forward results
├── Models: baseline_*.pkl, *.keras
└── Plots: *.png (predictions, learning curves, anomaly scores, drift, etc)
```

## ⚙️ Configuration Quick Reference

```python
# In config.py:

# Data
TARGET_TURBINE = "ALL"                    # Select turbine
FORBIDDEN_KEYWORDS = ["wind_speed", ...]  # Auto-dropped columns

# Features
USE_LAG_FEATURES = True
USE_ROLLING_FEATURES = True
LAG_STEPS = [1, 2, 3, 6, 12]             # Lag in timesteps
ROLLING_WINDOWS = [3, 6, 12]             # Window sizes

# Sequences (for GRU)
SEQ_LEN = 12                              # ~2 hours at 10-min resolution

# Models
TABULAR_DNN_CONFIG = {...}               # DNN: 256→128→64
GRU_CONFIG = {...}                       # GRU: 128→64
QUANTILE_DNN_CONFIG = {...}              # Quantiles: q10, q50, q90
AUTOENCODER_CONFIG = {...}               # Encoder: 128→64→32

# Backtesting
N_BACKTESTING_FOLDS = 3                  # Walk-forward folds
```

## 📈 Expected Outputs

### Metrics
- All models evaluated on held-out test set
- Regime-wise MAE (low/mid/high power)
- Walk-forward backtesting with fold-wise metrics

### Plots
- Predictions vs True (scatter)
- Error distribution (histogram)
- Learning curves (DL models)
- Cumulative drift over time
- Regime-wise MAE (bar chart)
- Anomaly score distribution
- Quantile predictions with uncertainty bands

### Models
- All trained models saved (.keras for TensorFlow, .pkl for sklearn/XGBoost)
- Can be loaded for inference or transfer learning

## 🔍 Data Validation

The pipeline automatically:
1. ✓ Validates X/Y columns exist
2. ✓ Parses dates and drops invalid rows
3. ✓ Verifies turbine codes are WT1-WT4
4. ✓ Converts TARGET to numeric
5. ✓ Removes wind-speed columns
6. ✓ Sorts chronologically
7. ✓ Checks train/val/test split validity

All validations are logged with clear error messages.

## 🛡️ Data Leakage Prevention

- ✓ Chronological train/val/test split
- ✓ Lags computed per-turbine to prevent cross-turbine leakage
- ✓ Preprocessor (scaler/imputer) fit ONLY on train set
- ✓ Sequences preserve temporal order
- ✓ Walk-forward backtesting with expanding windows

## 📝 Notes

- Models use MAE loss (more robust to outliers than MSE for power prediction)
- GRU sequences of length 12 = 2 hours of history (10-min SCADA resolution)
- Quantile regression outputs 3 values (q10, q50, q90) for probabilistic forecasting
- Autoencoder trained on training features only, anomaly scores computed on test set
- All plots saved as PNG at 300 DPI for publications

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| FileNotFoundError | Place engie_X.csv, engie_Y.csv in data/raw/ |
| ID mismatch | Verify both CSVs have matching ID values |
| Date parsing fails | Check Date_time format is pandas-compatible |
| Memory error | Use single turbine (TARGET_TURBINE = "WT1") |
| Model not converging | Lower learning_rate or increase epochs in config |

## 📚 Usage Examples

### Run for single turbine
```python
# config.py
TARGET_TURBINE = "WT1"
```

### Customize GRU sequence length
```python
# config.py
SEQ_LEN = 24  # 4 hours instead of 2
```

### Adjust backtesting folds
```python
# config.py
N_BACKTESTING_FOLDS = 5  # More granular validation
```

### Load and use trained model
```python
# After running main.py
from tensorflow import keras
model = keras.models.load_model("results/ALL/tabular_dnn.keras")
predictions = model.predict(X_test)
```

## ✨ Highlights

This project demonstrates:
- ✓ Production-grade code organization (modular, configurable)
- ✓ Comprehensive feature engineering (temporal, lag, rolling)
- ✓ Multiple model architectures (tabular, sequential, probabilistic, unsupervised)
- ✓ Advanced metrics (regime-wise, drift, quantile-specific)
- ✓ Proper validation (chronological, walk-forward)
- ✓ Complete visualization pipeline
- ✓ Type hints and error handling
- ✓ JSON logging of results for reproducibility

---

**Status**: ✅ Ready to use  
**Version**: 1.0.0  
**Date**: February 2026
