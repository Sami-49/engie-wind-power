import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from . import utils
import config
from config import IMPUTATION_METHOD, SCALING_METHOD

logger = logging.getLogger(__name__)


class Preprocessor:
    
    
    def __init__(self, imputation_method: str = "median", scaling_method: str = "standard"):
       
        self.imputation_method = imputation_method
        self.scaling_method = scaling_method
        
        self.imputer = SimpleImputer(strategy=imputation_method)
        
        if scaling_method == "standard":
            self.scaler = StandardScaler()
        elif scaling_method == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaling method: {scaling_method}")
        
        self.is_fitted = False
        self.feature_cols = None
        
        logger.info(f"Preprocessor initialized: imputation={imputation_method}, scaling={scaling_method}")
    
    def fit(self, df: pd.DataFrame, feature_cols: list) -> "Preprocessor":
        
        self.feature_cols = feature_cols
        
        self.imputer.fit(df[feature_cols])
        
        df_imputed = pd.DataFrame(
            self.imputer.transform(df[feature_cols]),
            columns=feature_cols,
            index=df.index
        )
        self.scaler.fit(df_imputed)
        
        self.is_fitted = True
        logger.info(f"✓ Preprocessor fitted on {len(df)} training samples")
        
        return self
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transform")
        
        # Impute
        df_imputed = pd.DataFrame(
            self.imputer.transform(df[self.feature_cols]),
            columns=self.feature_cols,
            index=df.index
        )
        
        # Scale
        df_scaled = pd.DataFrame(
            self.scaler.transform(df_imputed),
            columns=self.feature_cols,
            index=df.index
        )
        
        return df_scaled
    
    def fit_transform(self, df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
        self.fit(df, feature_cols)
        return self.transform(df)


def split_train_val_test(
    df: pd.DataFrame,
    time_col: str = "Date_time",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    turbine_col: str = "MAC_CODE",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    if turbine_col in df.columns:
        unique_turbines = df[turbine_col].unique()
        if len(unique_turbines) > 1:
            logger.info(f"Splitting per turbine: {unique_turbines}")
            dfs = []
            for turb in unique_turbines:
                turb_df = df[df[turbine_col] == turb].copy()
                train, val, test = utils.chronological_split(
                    turb_df, time_col, train_ratio, val_ratio
                )
                dfs.append((train, val, test))
            
            train_df = pd.concat([d[0] for d in dfs], ignore_index=False)
            val_df = pd.concat([d[1] for d in dfs], ignore_index=False)
            test_df = pd.concat([d[2] for d in dfs], ignore_index=False)
            
            return train_df, val_df, test_df
    
    return utils.chronological_split(df, time_col, train_ratio, val_ratio)


def prepare_features_and_target(
    df: pd.DataFrame,
    target_col: str = "TARGET",
    exclude_cols: list = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    
    if exclude_cols is None:
        exclude_cols = ["ID", "MAC_CODE", "Date_time", target_col]
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    logger.info(f"Prepared {X.shape[1]} features and target ({len(y)} samples)")
    
    return X, y, feature_cols


def create_preprocessor_and_split_data(
    df: pd.DataFrame,
    time_col: str = "Date_time",
    target_col: str = "TARGET",
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    imputation_method: str = IMPUTATION_METHOD,
    scaling_method: str = SCALING_METHOD,
    quick_run: bool = False,
) -> dict:

    logger.info("Starting preprocessing pipeline...")

    train_df, val_df, test_df = split_train_val_test(
        df, time_col, train_ratio, val_ratio
    )

    utils.check_data_leakage_time_based_split(
        train_df[time_col], val_df[time_col], test_df[time_col]
    )

    if quick_run and config.QUICK_RUN:
        train_val_df = pd.concat([train_df, val_df], ignore_index=True)
        max_train = config.QUICK_RUN_MAX_TRAIN
        if len(train_val_df) > max_train:
            train_val_df = train_val_df.sample(n=max_train, random_state=config.RANDOM_SEED)
        train_df, val_df, _ = utils.chronological_split(train_val_df, time_col, train_ratio, val_ratio)
        max_test = config.QUICK_RUN_MAX_TEST
        if len(test_df) > max_test:
            test_df = test_df.sample(n=max_test, random_state=config.RANDOM_SEED)

    train_X, train_y, feature_cols = prepare_features_and_target(train_df, target_col)
    val_X, val_y, _ = prepare_features_and_target(val_df, target_col)
    test_X, test_y, _ = prepare_features_and_target(test_df, target_col)

    train_X = train_X.astype('float32')
    val_X = val_X.astype('float32')
    test_X = test_X.astype('float32')
    train_y = train_y.astype('float32')
    val_y = val_y.astype('float32')
    test_y = test_y.astype('float32')

    preprocessor = Preprocessor(imputation_method, scaling_method)
    preprocessor.fit(train_X, feature_cols)

    train_X_processed = preprocessor.transform(train_X).astype('float32')
    val_X_processed = preprocessor.transform(val_X).astype('float32')
    test_X_processed = preprocessor.transform(test_X).astype('float32')

    logger.info("✓ Preprocessing pipeline complete")

    return {
        "train_X": train_X_processed,
        "train_y": train_y,
        "val_X": val_X_processed,
        "val_y": val_y,
        "test_X": test_X_processed,
        "test_y": test_y,
        "preprocessor": preprocessor,
        "feature_cols": feature_cols,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
    }
