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


def run_pipeline_for_turbine(df, metadata, turbine_name):
    logger.info("\n" + "=" * 80)
    logger.info(f"Running pipeline for turbine: {turbine_name}")
    logger.info("=" * 80)
    
    # Filter by turbine
    turbine = turbine_name
    df_turbine = data_handler.filter_by_turbine(df, turbine)
    logger.info(f"Filtered data shape for {turbine}: {df_turbine.shape}")
    
    # Engineering temporal features
    logger.info("Engineering temporal features...")
    df_turbine = temporal_features.engineer_temporal_features(
        df_turbine,
        use_calendar=config.USE_CALENDAR_FEATURES,
        use_lags=config.USE_LAG_FEATURES,
        use_rolling=config.USE_ROLLING_FEATURES,
        lag_steps=config.LAG_STEPS,
        rolling_windows=config.ROLLING_WINDOWS,
    )
    
    logger.info("Preprocessing data...")
    prep_result = preprocessor.create_preprocessor_and_split_data(
        df_turbine,
        time_col="Date_time",
        target_col="TARGET",
        train_ratio=config.TRAIN_RATIO,
        val_ratio=config.VAL_RATIO,
        imputation_method=config.IMPUTATION_METHOD,
        scaling_method=config.SCALING_METHOD,
        quick_run=config.QUICK_RUN,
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
        data_shape=df_turbine.shape,
        features=len(feature_cols),
        dropped_cols=metadata.get("dropped_wind_speed_columns", []),
        config=config.__dict__,
        filepath=config.get_run_info_path(turbine),
    )
    
    utils = __import__("src.utils", fromlist=["print_run_summary"])
    utils.print_run_summary(
        turbine,
        df_turbine.shape[0],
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

    if config.QUICK_RUN:
        baseline_cfg = {
            "ridge": {"alpha": 1.0},
            "rf": {"n_estimators": 120, "max_depth": 18, "n_jobs": -1, "random_state": config.RANDOM_SEED},
            "gb": {"n_estimators": 180, "max_depth": 3, "learning_rate": 0.08, "random_state": config.RANDOM_SEED},
        }
    else:
        baseline_cfg = config.BASELINE_MODELS

    baseline_result = baselines.train_baseline_models(
        train_X.values.astype('float32'),
        train_y.values.astype('float32'),
        val_X.values.astype('float32'),
        val_y.values.astype('float32'),
        test_X.values.astype('float32'),
        test_y.values.astype('float32'),
        baseline_cfg,
    )
    
    baseline_models_obj = baseline_result["models"]
    baseline_test_preds = baseline_result["test_predictions"]
    
    baseline_metrics_all = {}
    for model_name, y_pred in baseline_test_preds.items():
        metrics = eval_obj.evaluate_predictions(
            test_y.values.astype('float32'),
            y_pred.astype('float32') if hasattr(y_pred, 'astype') else y_pred,
            model_name=model_name,
            regime_quantiles=config.POWER_REGIMES,
        )
        baseline_metrics_all[model_name] = metrics

    logger.info("\nBaseline summary:")
    for mname, mm in baseline_metrics_all.items():
        logger.info(f"  {mname}: MAE={mm.get('mae'):.4f}, RMSE={mm.get('rmse'):.4f}, R2={mm.get('r2'):.4f}")
    
    baseline_metrics_path = config.get_metrics_path(turbine, "baseline")
    eval_obj.save_metrics(baseline_metrics_all, "baseline", baseline_metrics_path)
    
    plotting.plot_model_comparison(
        {name: m for name, m in baseline_metrics_all.items()},
        metric="mae",
        title=f"Baseline Model Comparison - {turbine}",
        filepath=config.get_plot_path(turbine, "baseline_comparison"),
    )
    
    for model_name, model in baseline_models_obj.models.items():
        if model_name in baseline_cfg:
            model_path = config.get_model_path(turbine, f"baseline_{model_name}")
            baseline_models_obj.save(model_name, model_path)
    
    if not config.QUICK_RUN:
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
        df_turbine,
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
    
    if not config.QUICK_RUN:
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
    logger.info("TURBINE PIPELINE COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Results saved to: {config.get_turbine_results_dir(turbine)}")
    logger.info(f"Turbine {turbine} finished successfully.\n")


def main():
    logger.info("=" * 80)
    logger.info("ENGIE Wind Power Deep Learning Prediction Project")
    logger.info("=" * 80)
    
    # Determine which turbines to train and load data accordingly
    if config.TARGET_TURBINE == "ALL":
        # Backward compatible: load full dataset and run pipeline once
        try:
            df, metadata = data_handler.load_and_merge_data(
                config.X_CSV_FILE,
                config.Y_CSV_FILE,
                turbine="ALL",
            )
        except FileNotFoundError as e:
            logger.error(f"Fatal: {e}")
            logger.error(f"Place engie_X.csv and engie_Y.csv in {config.DATA_RAW_PATH}")
            return

        logger.info(f"Loaded data shape: {df.shape}")
        logger.info("Will train on: ['ALL'] (full dataset)")

        try:
            run_pipeline_for_turbine(df, metadata, "ALL")
            turbines_to_train = ["ALL"]
        except Exception as e:
            logger.error(f"Error training on ALL: {e}")
            return
    else:
        # Per-turbine mode: load and process each turbine separately to limit memory
        turbines_to_train = config.TURBINES
        logger.info(f"Will train on (per-turbine): {turbines_to_train}")

        for turbine_name in turbines_to_train:
            try:
                df_turb, metadata = data_handler.load_and_merge_data(
                    config.X_CSV_FILE,
                    config.Y_CSV_FILE,
                    turbine=turbine_name,
                )
            except Exception as e:
                logger.error(f"Error loading data for {turbine_name}: {e}")
                logger.error("Continuing with next turbine...")
                continue

            try:
                run_pipeline_for_turbine(df_turb, metadata, turbine_name)
            except Exception as e:
                logger.error(f"Error training turbine {turbine_name}: {e}")
                logger.error("Continuing with next turbine...")
                continue
    
    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("ALL TURBINES COMPLETED")
    logger.info("=" * 80)
    logger.info("Training finished for all selected turbines:")
    for turbine in turbines_to_train:
        logger.info(f"  ✓ {turbine} -> {config.get_turbine_results_dir(turbine)}")
    logger.info("=" * 80 + "\n")


if __name__ == "__main__":
    main()
