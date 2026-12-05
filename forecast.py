"""
forecast.py — Sales forecasting logic using a trained LightGBM model.
"""

import json
import functools
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = str(BASE_DIR / "models" / "final_lgb_model.txt")
DEFAULT_CONFIG_PATH = str(BASE_DIR / "models" / "feature_config.json")


@functools.lru_cache(maxsize=4)
def load_model(model_path: str = DEFAULT_MODEL_PATH):
    """Load a saved LightGBM model from disk and cache it in memory.

    Uses functools.lru_cache so the model file is read only once per
    unique path, regardless of how many times this function is called.
    """
    model = lgb.Booster(model_file=model_path)
    return model


@functools.lru_cache(maxsize=4)
def load_feature_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict:
    """Load feature configuration from JSON and cache it in memory."""
    with open(config_path, "r") as f:
        return json.load(f)


def encode_categoricals(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Encode categorical string columns to their numeric codes using
    the category_maps defined in feature_config.json.

    Any value not found in the map is encoded as -1 (unknown category)
    so the model receives a valid numeric input instead of raising a
    dtype error.

    Args:
        df: DataFrame that may contain raw string categorical columns.
        config: Feature configuration dictionary containing 'category_maps'.

    Returns:
        Copy of df with all mapped categorical columns converted to int.
    """
    df = df.copy()
    category_maps: dict = config.get("category_maps", {})

    for col, mapping in category_maps.items():
        if col in df.columns:
            # JSON keys are always strings, but store_nbr may already
            # be numeric in the DataFrame — normalise to str first.
            df[col] = (
                df[col]
                .astype(str)
                .map(mapping)       # str → int via the lookup table
                .fillna(-1)         # unseen / NaN values → -1
                .astype(int)
            )

    return df


def prepare_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Encode categoricals and select only the features the model was
    trained on, in the correct order.

    Args:
        df: Raw input DataFrame.
        config: Feature configuration dictionary.

    Returns:
        DataFrame with encoded, selected features ready for inference.
    """
    # Step 1 — encode all categorical string columns to numeric
    df = encode_categoricals(df, config)

    # Step 2 — select the exact feature columns used during training.
    #           The correct key is 'selected_features', not 'features'.
    features = config.get("selected_features", [])
    if features:
        # Guard: only keep columns that actually exist in df
        available = [f for f in features if f in df.columns]
        df = df[available]

    return df


def predict_sales(
    df: pd.DataFrame,
    model_path: str = DEFAULT_MODEL_PATH,
    config_path: str = DEFAULT_CONFIG_PATH,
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


def generate_forecast_dates(start_date: str, horizon: int = 7) -> pd.DatetimeIndex:
    """Generate a date range for the forecast horizon.

    Args:
        start_date: The first date of the forecast window (inclusive).
        horizon: Number of days to forecast. Defaults to 7 to match
                 the model's forecast_horizon_days in feature_config.json.

    Returns:
        DatetimeIndex covering [start_date, start_date + horizon days).
    """
    return pd.date_range(start=start_date, periods=horizon, freq="D")
