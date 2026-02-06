import logging
from typing import Dict, Tuple

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

logger = logging.getLogger(__name__)


def build_autoencoder(
    input_dim: int,
    encoding_dim: int = 32,
    hidden_dims: list = None,
    dropout_rate: float = 0.2,
) -> Tuple[keras.Model, keras.Model]:
    if hidden_dims is None:
        hidden_dims = [128, 64]
    
    # Encoder
    input_layer = layers.Input(shape=(input_dim,))
    x = layers.Dense(hidden_dims[0], activation="relu")(input_layer)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(hidden_dims[1], activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    encoded = layers.Dense(encoding_dim, activation="relu", name="bottleneck")(x)
    
    encoder = keras.Model(input_layer, encoded)
    
    # Decoder
    x = layers.Dense(hidden_dims[1], activation="relu")(encoded)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(hidden_dims[0], activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    decoded = layers.Dense(input_dim, activation="linear")(x)
    
    # Full autoencoder
    autoencoder = keras.Model(input_layer, decoded)
    
    return autoencoder, encoder


def compile_autoencoder(
    model: keras.Model,
    learning_rate: float = 0.001,
) -> keras.Model:
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model


def train_autoencoder(
    model: keras.Model,
    X_train: np.ndarray,
    X_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 32,
    early_stopping_patience: int = 5,
    verbose: int = 1,
) -> Dict:
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=early_stopping_patience,
        restore_best_weights=True,
        verbose=verbose,
    )
    
    history = model.fit(
        X_train,
        X_train,  
        validation_data=(X_val, X_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=verbose,
    )
    
    return history.history


def compute_anomaly_scores(
    model: keras.Model,
    X: np.ndarray,
) -> np.ndarray:
    X_reconstructed = model.predict(X, verbose=0)
    reconstruction_error = np.mean(np.square(X - X_reconstructed), axis=1)
    return reconstruction_error


def detect_anomalies(
    anomaly_scores: np.ndarray,
    percentile: float = 95.0,
) -> np.ndarray:
    threshold = np.percentile(anomaly_scores, percentile)
    return anomaly_scores > threshold
