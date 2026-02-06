import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
import joblib

logger = logging.getLogger(__name__)


class BaselineModels:
    
    def __init__(self, config: Dict):
        self.config = config
        self.models = {}
        self._build_models()
    
    def _build_models(self) -> None:
        # Ridge Regression
        ridge_cfg = self.config.get("ridge", {})
        self.models["ridge"] = Ridge(**ridge_cfg)
        
        # Random Forest
        rf_cfg = self.config.get("rf", {})
        self.models["rf"] = RandomForestRegressor(**rf_cfg)
        
        # Gradient Boosting
        gb_cfg = self.config.get("gb", {})
        self.models["gb"] = GradientBoostingRegressor(**gb_cfg)
        
        # XGBoost
        xgb_cfg = self.config.get("xgb", {})
        self.models["xgb"] = XGBRegressor(**xgb_cfg, verbosity=0)
        
        logger.info(f"Initialized {len(self.models)} baseline models")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray) -> None:
        logger.info("Training Ridge...")
        self.models["ridge"].fit(X_train, y_train)
        
        logger.info("Training Random Forest...")
        self.models["rf"].fit(X_train, y_train)
        
        logger.info("Training Gradient Boosting...")
        self.models["gb"].fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=0,
        )
        
        logger.info("Training XGBoost...")
        self.models["xgb"].fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=10,
            verbose=False,
        )
        
        logger.info("✓ All baseline models trained")
    
    def predict(self, X: np.ndarray, model_name: str = None) -> Dict[str, np.ndarray]:
        results = {}
        
        if model_name:
            if model_name in self.models:
                results[model_name] = self.models[model_name].predict(X)
            else:
                raise ValueError(f"Unknown model: {model_name}")
        else:
            for name, model in self.models.items():
                results[name] = model.predict(X)
        
        return results
    
    def save_all(self, filepaths: Dict[str, str]) -> None:
        for model_name, filepath in filepaths.items():
            if model_name in self.models:
                joblib.dump(self.models[model_name], filepath)
                logger.info(f"Saved {model_name} to {filepath}")
    
    def save(self, model_name: str, filepath: str) -> None:
        if model_name in self.models:
            joblib.dump(self.models[model_name], filepath)
            logger.info(f"Saved {model_name} to {filepath}")


def train_baseline_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    baseline_config: Dict,
) -> Dict:
    baselines = BaselineModels(baseline_config)
    baselines.train(X_train, y_train, X_val, y_val)
    
    preds_val = baselines.predict(X_val)
    preds_test = baselines.predict(X_test)
    
    return {
        "models": baselines,
        "val_predictions": preds_val,
        "test_predictions": preds_test,
    }
