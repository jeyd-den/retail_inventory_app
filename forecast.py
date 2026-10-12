"""
forecast.py — Sales forecasting logic using a trained LightGBM model.
"""

import json
import numpy as np
import pandas as pd
import lightgbm as lgb


def load_model(model_path: str = "models/final_lgb_model.txt"):
    """Load a saved LightGBM model from disk."""
    model = lgb.Booster(model_file=model_path)
    return model


def load_feature_config(config_path: str = "models/feature_config.json") -> dict:
    """Load feature configuration from JSON."""
    with open(config_path, "r") as f:
        return json.load(f)


def prepare_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Prepare features for prediction based on the feature config.

    Args:
        df: Raw input DataFrame.
        config: Feature configuration dictionary.

    Returns:
        DataFrame with selected features ready for inference.
    """
    features = config.get("features", [])
    return df[features] if features else df


def predict_sales(
    df: pd.DataFrame,
    model_path: str = "models/final_lgb_model.txt",
    config_path: str = "models/feature_config.json",
) -> pd.Series:
    """
    Run sales forecasting using the trained LightGBM model.

    Args:
        df: Input DataFrame with feature columns.
        model_path: Path to the saved model file.
        config_path: Path to the feature config JSON.

    Returns:
        Series of predicted sales values.
    """
    model = load_model(model_path)
    config = load_feature_config(config_path)
    X = prepare_features(df, config)
    predictions = model.predict(X)
    return pd.Series(predictions, index=df.index, name="predicted_sales")


def generate_forecast_dates(start_date: str, horizon: int = 30) -> pd.DatetimeIndex:
    """Generate a date range for the forecast horizon."""
    return pd.date_range(start=start_date, periods=horizon, freq="D")
