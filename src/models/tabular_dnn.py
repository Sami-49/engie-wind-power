import logging
from typing import Dict, Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

logger = logging.getLogger(__name__)


def build_tabular_dnn(
    input_dim: int,
    hidden_dims: list = None,
    dropout_rate: float = 0.3,
) -> keras.Model:
    if hidden_dims is None:
        hidden_dims = [256, 128, 64]
    
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(hidden_dims[0], activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(hidden_dims[1], activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(hidden_dims[2], activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(1),  
    ])
    
    return model


def compile_tabular_dnn(
    model: keras.Model,
    learning_rate: float = 0.001,
) -> keras.Model:
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mae", metrics=["mae"])
    return model


def train_tabular_dnn(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 100,
    batch_size: int = 32,
    early_stopping_patience: int = 10,
    reduce_lr_patience: int = 5,
    reduce_lr_factor: float = 0.5,
    verbose: int = 1,
) -> Dict:
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=early_stopping_patience,
        restore_best_weights=True,
        verbose=verbose,
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=reduce_lr_factor,
        patience=reduce_lr_patience,
        verbose=verbose,
    )
    
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, reduce_lr],
        verbose=verbose,
    )
    
    return history.history


def predict_tabular_dnn(
    model: keras.Model,
    X: np.ndarray,
) -> np.ndarray:
    return model.predict(X, verbose=0).flatten()
