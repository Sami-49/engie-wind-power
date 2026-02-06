import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

tf.random.set_seed(42)
np.random.seed(42)

import config
from src import (
    data_handler,
    temporal_features,
    preprocessor,
    sequence_dataset,
    baselines,
    metrics_plus,
    plotting,
    backtesting,
    evaluator,
)
from src.models import tabular_dnn, gru_seq, quantile_dnn, autoencoder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    logger.info("=" * 80)
    logger.info("ENGIE Wind Power Deep Learning Prediction Project")
    logger.info("=" * 80)
    try:
        df, metadata = data_handler.load_and_merge_data(
            config.X_CSV_FILE,
            config.Y_CSV_FILE,
        )
    except FileNotFoundError as e:
        logger.error(f"Fatal: {e}")
        logger.error(f"Place engie_X.csv and engie_Y.csv in {config.DATA_RAW_PATH}")
        return
    
    logger.info(f"Loaded data shape: {df.shape}")
    
    df = data_handler.filter_by_turbine(df, config.TARGET_TURBINE)
    turbine = config.TARGET_TURBINE

    logger.info("Engineering temporal features...")
    df = temporal_features.engineer_temporal_features(
        df,
        use_calendar=config.USE_CALENDAR_FEATURES,
        use_lags=config.USE_LAG_FEATURES,
        use_rolling=config.USE_ROLLING_FEATURES,
        lag_steps=config.LAG_STEPS,
        rolling_windows=config.ROLLING_WINDOWS,
    )
    
    logger.info("Preprocessing data...")
    prep_result = preprocessor.create_preprocessor_and_split_data(
        df,
        time_col="Date_time",
        target_col="TARGET",
        train_ratio=config.TRAIN_RATIO,
        val_ratio=config.VAL_RATIO,
        imputation_method=config.IMPUTATION_METHOD,
        scaling_method=config.SCALING_METHOD,
    )
    
    train_X = prep_result["train_X"]
    train_y = prep_result["train_y"]
    val_X = prep_result["val_X"]
    val_y = prep_result["val_y"]
    test_X = prep_result["test_X"]
    test_y = prep_result["test_y"]
    feature_cols = prep_result["feature_cols"]
    train_df = prep_result["train_df"]
    val_df = prep_result["val_df"]
    test_df = prep_result["test_df"]
    
    logger.info(f"Feature columns: {len(feature_cols)}")
    
    eval_obj = evaluator.ModelEvaluator(turbine, config.get_turbine_results_dir(turbine))
    eval_obj.save_run_info(
        data_shape=df.shape,
        features=len(feature_cols),
        dropped_cols=metadata.get("dropped_wind_speed_columns", []),
        config=config.__dict__,
        filepath=config.get_run_info_path(turbine),
    )
    
    utils = __import__("src.utils", fromlist=["print_run_summary"])
    utils.print_run_summary(
        turbine,
        df.shape[0],
        len(feature_cols),
        metadata.get("dropped_wind_speed_columns", []),
        {
            "SEQ_LEN": config.SEQ_LEN,
            "TARGET_TURBINE": config.TARGET_TURBINE,
            "TRAIN_RATIO": config.TRAIN_RATIO,
            "VAL_RATIO": config.VAL_RATIO,
            "TEST_RATIO": config.TEST_RATIO,
        },
    )
    
    logger.info("\n" + "=" * 80)
    logger.info("Training Baseline Models")
    logger.info("=" * 80)
    
    baseline_result = baselines.train_baseline_models(
        train_X.values,
        train_y.values,
        val_X.values,
        val_y.values,
        test_X.values,
        test_y.values,
        config.BASELINE_MODELS,
    )
    
    baseline_models_obj = baseline_result["models"]
    baseline_test_preds = baseline_result["test_predictions"]
    
    baseline_metrics_all = {}
    for model_name, y_pred in baseline_test_preds.items():
        metrics = eval_obj.evaluate_predictions(
            test_y.values,
            y_pred,
            model_name=model_name,
            regime_quantiles=config.POWER_REGIMES,
        )
        baseline_metrics_all[model_name] = metrics
    
    baseline_metrics_path = config.get_metrics_path(turbine, "baseline")
    eval_obj.save_metrics(baseline_metrics_all, "baseline", baseline_metrics_path)
    
    plotting.plot_model_comparison(
        {name: m for name, m in baseline_metrics_all.items()},
        metric="mae",
        title=f"Baseline Model Comparison - {turbine}",
        filepath=config.get_plot_path(turbine, "baseline_comparison"),
    )
    
    for model_name, model in baseline_models_obj.models.items():
        model_path = config.get_model_path(turbine, f"baseline_{model_name}")
        baseline_models_obj.save(model_name, model_path)
    
    logger.info("\n" + "=" * 80)
    logger.info("Training Tabular DNN")
    logger.info("=" * 80)
    
    dnn_model = tabular_dnn.build_tabular_dnn(
        input_dim=len(feature_cols),
        hidden_dims=config.TABULAR_DNN_CONFIG["hidden_dims"],
        dropout_rate=config.TABULAR_DNN_CONFIG["dropout_rate"],
    )
    tabular_dnn.compile_tabular_dnn(dnn_model, learning_rate=config.TABULAR_DNN_CONFIG["learning_rate"])
    
    history_dnn = tabular_dnn.train_tabular_dnn(
        dnn_model,
        train_X.values,
        train_y.values,
        val_X.values,
        val_y.values,
        epochs=config.TABULAR_DNN_CONFIG["epochs"],
        batch_size=config.BATCH_SIZE,
        early_stopping_patience=config.TABULAR_DNN_CONFIG["early_stopping_patience"],
        reduce_lr_patience=config.TABULAR_DNN_CONFIG["reduce_lr_patience"],
        reduce_lr_factor=config.TABULAR_DNN_CONFIG["reduce_lr_factor"],
        verbose=0,
    )
    
    y_pred_dnn_test = tabular_dnn.predict_tabular_dnn(dnn_model, test_X.values)
    
    metrics_dnn = eval_obj.evaluate_predictions(
        test_y.values,
        y_pred_dnn_test,
        model_name="Tabular DNN",
        regime_quantiles=config.POWER_REGIMES,
    )
    eval_obj.save_metrics(metrics_dnn, "tabular_dnn", config.get_metrics_path(turbine, "tabular_dnn"))
    dnn_model.save(config.get_model_path(turbine, "tabular_dnn"))
    
    plotting.plot_learning_curves(
        history_dnn,
        title=f"Tabular DNN Learning Curves - {turbine}",
        filepath=config.get_plot_path(turbine, "dnn_learning_curves"),
    )
    
    plotting.plot_predictions_vs_true(
        test_y.values,
        y_pred_dnn_test,
        title=f"Tabular DNN: Predictions vs True - {turbine}",
        filepath=config.get_plot_path(turbine, "dnn_predictions_vs_true"),
    )
    
    logger.info("\n" + "=" * 80)
    logger.info("Training GRU Sequence Model")
    logger.info("=" * 80)
    
    seq_data = sequence_dataset.prepare_sequences_for_training(
        train_df,
        val_df,
        test_df,
        feature_cols,
        target_col="TARGET",
        group_col="MAC_CODE",
        time_col="Date_time",
        seq_len=config.SEQ_LEN,
    )
    
    X_train_seq = seq_data["X_train"]
    y_train_seq = seq_data["y_train"]
    X_val_seq = seq_data["X_val"]
    y_val_seq = seq_data["y_val"]
    X_test_seq = seq_data["X_test"]
    y_test_seq = seq_data["y_test"]
    
    logger.info(f"Sequence shapes: train {X_train_seq.shape}, val {X_val_seq.shape}, test {X_test_seq.shape}")
    
    gru_model = gru_seq.build_gru_seq_model(
        seq_len=config.SEQ_LEN,
        n_features=len(feature_cols),
        gru_units_1=config.GRU_CONFIG["gru_units_1"],
        gru_units_2=config.GRU_CONFIG["gru_units_2"],
        dense_units=config.GRU_CONFIG["dense_units"],
        dropout_rate=config.GRU_CONFIG["dropout_rate"],
    )
    gru_seq.compile_gru_seq_model(gru_model, learning_rate=config.GRU_CONFIG["learning_rate"])
    
    history_gru = gru_seq.train_gru_seq_model(
        gru_model,
        X_train_seq,
        y_train_seq,
        X_val_seq,
        y_val_seq,
        epochs=config.GRU_CONFIG["epochs"],
        batch_size=config.BATCH_SIZE,
        early_stopping_patience=config.GRU_CONFIG["early_stopping_patience"],
        reduce_lr_patience=config.GRU_CONFIG["reduce_lr_patience"],
        reduce_lr_factor=config.GRU_CONFIG["reduce_lr_factor"],
        verbose=0,
    )
    
    y_pred_gru_test = gru_seq.predict_gru_seq_model(gru_model, X_test_seq)
    
    metrics_gru = eval_obj.evaluate_predictions(
        y_test_seq,
        y_pred_gru_test,
        model_name="GRU Sequential",
        regime_quantiles=config.POWER_REGIMES,
    )
    eval_obj.save_metrics(metrics_gru, "gru", config.get_metrics_path(turbine, "gru"))
    gru_model.save(config.get_model_path(turbine, "gru_seq"))
    
    plotting.plot_learning_curves(
        history_gru,
        title=f"GRU Learning Curves - {turbine}",
        filepath=config.get_plot_path(turbine, "gru_learning_curves"),
    )
    
    logger.info("\n" + "=" * 80)
    logger.info("Training Quantile DNN")
    logger.info("=" * 80)
    
    quantile_model, quantile_names = quantile_dnn.build_quantile_dnn(
        input_dim=len(feature_cols),
        hidden_dims=config.QUANTILE_DNN_CONFIG["hidden_dims"],
        dropout_rate=config.QUANTILE_DNN_CONFIG["dropout_rate"],
        quantiles=config.QUANTILE_DNN_CONFIG["quantiles"],
    )
    quantile_dnn.compile_quantile_dnn(
        quantile_model,
        quantile_names,
        quantiles=config.QUANTILE_DNN_CONFIG["quantiles"],
        learning_rate=config.QUANTILE_DNN_CONFIG["learning_rate"],
    )
    
    history_quantile = quantile_dnn.train_quantile_dnn(
        quantile_model,
        train_X.values,
        train_y.values,
        val_X.values,
        val_y.values,
        quantile_names=quantile_names,
        epochs=config.QUANTILE_DNN_CONFIG["epochs"],
        batch_size=config.BATCH_SIZE,
        early_stopping_patience=config.QUANTILE_DNN_CONFIG["early_stopping_patience"],
        reduce_lr_patience=config.QUANTILE_DNN_CONFIG["reduce_lr_patience"],
        reduce_lr_factor=config.QUANTILE_DNN_CONFIG["reduce_lr_factor"],
        verbose=0,
    )
    
    q_preds_test = quantile_dnn.predict_quantile_dnn(
        quantile_model,
        test_X.values,
        quantile_names=quantile_names,
    )
    
    metrics_quantile = eval_obj.evaluate_quantile_predictions(
        test_y.values,
        q_preds_test,
        model_name="Quantile DNN",
        quantiles=config.QUANTILE_DNN_CONFIG["quantiles"],
    )
    eval_obj.save_metrics(metrics_quantile, "quantile", config.get_metrics_path(turbine, "quantile"))
    quantile_model.save(config.get_model_path(turbine, "quantile_dnn"))
    
    plotting.plot_quantile_predictions(
        test_y.values,
        q_preds_test["q10"],
        q_preds_test["q50"],
        q_preds_test["q90"],
        title=f"Quantile DNN Predictions - {turbine}",
        filepath=config.get_plot_path(turbine, "quantile_predictions"),
    )
    
    logger.info("\n" + "=" * 80)
    logger.info("Training Autoencoder for Anomaly Detection")
    logger.info("=" * 80)
    
    ae_model, encoder = autoencoder.build_autoencoder(
        input_dim=len(feature_cols),
        encoding_dim=config.AUTOENCODER_CONFIG["encoding_dim"],
        hidden_dims=config.AUTOENCODER_CONFIG["hidden_dims"],
        dropout_rate=config.AUTOENCODER_CONFIG["dropout_rate"],
    )
    autoencoder.compile_autoencoder(ae_model, learning_rate=config.AUTOENCODER_CONFIG["learning_rate"])
    
    history_ae = autoencoder.train_autoencoder(
        ae_model,
        train_X.values,
        val_X.values,
        epochs=config.AUTOENCODER_CONFIG["epochs"],
        batch_size=config.AUTOENCODER_CONFIG["batch_size"],
        early_stopping_patience=config.AUTOENCODER_CONFIG["early_stopping_patience"],
        verbose=0,
    )
    
    anomaly_scores_train = autoencoder.compute_anomaly_scores(ae_model, train_X.values)
    anomaly_scores_test = autoencoder.compute_anomaly_scores(ae_model, test_X.values)
    
    metrics_ae = eval_obj.evaluate_anomaly_scores(
        anomaly_scores_test,
        model_name="Autoencoder",
    )
    eval_obj.save_metrics(metrics_ae, "autoencoder", config.get_metrics_path(turbine, "autoencoder"))
    ae_model.save(config.get_model_path(turbine, "autoencoder"))
    
    plotting.plot_anomaly_scores(
        anomaly_scores_test,
        title=f"Autoencoder Anomaly Scores - {turbine}",
        filepath=config.get_plot_path(turbine, "anomaly_scores"),
    )
    
    logger.info("\n" + "=" * 80)
    logger.info("Running Walk-Forward Backtesting on Baseline (XGBoost)")
    logger.info("=" * 80)
    
    def train_xgb(train_df, features):
        from src.preprocessor import Preprocessor
        from xgboost import XGBRegressor
        
        X = train_df[features].values
        y = train_df["TARGET"].values
        
        model = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, verbosity=0)
        model.fit(X, y)
        return model
    
    def predict_xgb(model, test_df, features):
        X = test_df[features].values
        return model.predict(X)
    
    backtesting_result = backtesting.run_backtesting_walk_forward(
        df,
        train_model_fn=train_xgb,
        predict_fn=predict_xgb,
        n_splits=config.N_BACKTESTING_FOLDS,
        min_train_size=config.MIN_TRAIN_SIZE,
        time_col="Date_time",
        feature_cols=feature_cols,
        target_col="TARGET",
    )
    
    backtesting_path = config.get_metrics_path(turbine, "backtesting")
    with open(backtesting_path, "w") as f:
        json.dump(backtesting_result["aggregated_metrics"], f, indent=2, default=str)
    logger.info(f"Saved backtesting results to {backtesting_path}")
    
    logger.info("\n" + "=" * 80)
    logger.info("Generating Summary Plots")
    logger.info("=" * 80)
    
    plotting.plot_error_distribution(
        test_y.values,
        y_pred_dnn_test,
        title=f"DNN Error Distribution - {turbine}",
        filepath=config.get_plot_path(turbine, "dnn_error_distribution"),
    )
    
    plotting.plot_drift_over_time(
        test_y.values,
        y_pred_dnn_test,
        title=f"DNN Cumulative Drift - {turbine}",
        filepath=config.get_plot_path(turbine, "dnn_drift"),
    )
    
    if "regime_wise_mae" in metrics_dnn:
        plotting.plot_regime_wise_mae(
            metrics_dnn["regime_wise_mae"],
            title=f"DNN MAE by Power Regime - {turbine}",
            filepath=config.get_plot_path(turbine, "regime_wise_mae"),
        )
    
    logger.info("\n" + "=" * 80)
    logger.info("EXECUTION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Results saved to: {config.get_turbine_results_dir(turbine)}")
    logger.info("")
    logger.info("Output files:")
    logger.info(f"  - run_info.json: Dataset and config summary")
    logger.info(f"  - baseline_metrics.json: Baseline model results")
    logger.info(f"  - tabular_dnn_metrics.json: DNN results")
    logger.info(f"  - gru_metrics.json: GRU sequence model results")
    logger.info(f"  - quantile_metrics.json: Quantile regression results")
    logger.info(f"  - autoencoder_metrics.json: Anomaly detection results")
    logger.info(f"  - backtesting_metrics.json: Walk-forward validation results")
    logger.info(f"  - *.keras: Trained TensorFlow models")
    logger.info(f"  - *.pkl: Trained scikit-learn/XGBoost models")
    logger.info(f"  - *.png: Visualization plots")
    logger.info("=" * 80 + "\n")


if __name__ == "__main__":
    main()
