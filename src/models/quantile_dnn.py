import logging
from typing import Dict

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

logger = logging.getLogger(__name__)


def quantile_loss_factory(quantile: float):
    def quantile_loss(y_true, y_pred):
        error = y_true - y_pred
        return tf.reduce_mean(tf.where(error < 0, (quantile - 1) * error, quantile * error))
    return quantile_loss


def build_quantile_dnn(
    input_dim: int,
    hidden_dims: list = None,
    dropout_rate: float = 0.3,
    quantiles: list = None,
) -> keras.Model:
    if hidden_dims is None:
        hidden_dims = [256, 128, 64]
    if quantiles is None:
        quantiles = [0.1, 0.5, 0.9]
    
    inputs = layers.Input(shape=(input_dim,))
    x = layers.Dense(hidden_dims[0], activation="relu")(inputs)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(hidden_dims[1], activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(hidden_dims[2], activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    
    outputs = []
    quantile_names = []
    for q in quantiles:
        q_name = f"q{int(q*100)}"
        quantile_names.append(q_name)
        out = layers.Dense(1, name=q_name)(x)
        outputs.append(out)
    
    model = keras.Model(inputs=inputs, outputs=outputs)
    
    return model, quantile_names


def compile_quantile_dnn(
    model: keras.Model,
    quantile_names: list,
    quantiles: list = None,
    learning_rate: float = 0.001,
) -> keras.Model:
    if quantiles is None:
        quantiles = [0.1, 0.5, 0.9]
    losses = {q_name: quantile_loss_factory(q) for q_name, q in zip(quantile_names, quantiles)}
    
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss=losses, metrics={"q50": "mae"})
    
    return model


def train_quantile_dnn(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    quantile_names: list = None,
    epochs: int = 100,
    batch_size: int = 32,
    early_stopping_patience: int = 10,
    reduce_lr_patience: int = 5,
    reduce_lr_factor: float = 0.5,
    verbose: int = 1,
) -> Dict:
    if quantile_names is None:
        quantile_names = ["q10", "q50", "q90"]
    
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
    y_train_dict = {q_name: y_train for q_name in quantile_names}
    y_val_dict = {q_name: y_val for q_name in quantile_names}
    
    history = model.fit(
        X_train,
        y_train_dict,
        validation_data=(X_val, y_val_dict),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop, reduce_lr],
        verbose=verbose,
    )
    
    return history.history


def predict_quantile_dnn(
    model: keras.Model,
    X: np.ndarray,
    quantile_names: list = None,
) -> Dict[str, np.ndarray]:
    if quantile_names is None:
        quantile_names = ["q10", "q50", "q90"]
    
    preds = model.predict(X, verbose=0)
    result = {}
    for q_name, q_pred in zip(quantile_names, preds):
        result[q_name] = q_pred.flatten()
    
    return result
