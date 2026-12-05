"""
api.py — FastAPI REST backend for the Retail Inventory & Sales Forecasting app.

Run with:
    uvicorn api:app --reload --port 8000

Endpoints
---------
GET /health                         App & data health check
GET /api/families                   List of product families
GET /api/stores                     List of store numbers
GET /api/inventory                  Inventory status for all families
GET /api/forecast                   7-day sales forecast for a family/store
GET /api/order                      Order quantity recommendation
"""

import os
import json
import functools
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from forecast import load_model, load_feature_config, generate_forecast_dates, predict_sales
from inventory import (
    calculate_reorder_point,
    calculate_safety_stock,
    get_inventory_status,
    recommend_order_quantity,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Retail Inventory API",
    description="REST API powering the Retail Inventory & Sales Forecasting dashboard.",
    version="1.0.0",
)

# Allow requests from any origin so the HTML frontend can call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

# Serve the frontend folder as static files at /static
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ---------------------------------------------------------------------------
# Data loader (cached)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _load_data() -> pd.DataFrame:
    """Load and cache the featured dataset from disk."""
    full_path = BASE_DIR / "data" / "featured_data.csv"
    deploy_path = BASE_DIR / "data" / "featured_data_deploy.csv.gz"
    if full_path.exists() and full_path.stat().st_size > 1024 and not os.getenv("USE_DEPLOY_DATA"):
        data_path = full_path
    elif deploy_path.exists():
        data_path = deploy_path
    else:
        raise FileNotFoundError(f"Dataset not found at {full_path} or {deploy_path}")
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    # Simulate current_stock per (store, family) if not in dataset
    if "current_stock" not in df.columns:
        rng = np.random.default_rng(seed=42)
        keys = df[["store_nbr", "family"]].drop_duplicates()
        keys["current_stock"] = rng.integers(0, 100, size=len(keys))
        df = df.merge(keys, on=["store_nbr", "family"], how="left")

    return df


def get_data() -> pd.DataFrame:
    try:
        return _load_data()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def serve_frontend():
    """Serve the HTML dashboard."""
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Frontend not found. Place index.html in the frontend/ folder."}


@app.get("/health")
def health():
    """Health-check endpoint — returns app status and dataset stats."""
    try:
        df = get_data()
        return {
            "status": "ok",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "dataset": {
                "rows": len(df),
                "families": int(df["family"].nunique()),
                "stores": int(df["store_nbr"].nunique()),
                "date_range": {
                    "from": str(df["date"].min().date()),
                    "to": str(df["date"].max().date()),
                },
            },
            "model": {
                "file": "models/final_lgb_model.txt",
                "loaded": (BASE_DIR / "models" / "final_lgb_model.txt").exists(),
            },
        }
    except HTTPException:
        return {"status": "degraded", "detail": "Data unavailable"}


@app.get("/api/families")
def get_families():
    """Return sorted list of all product families."""
    df = get_data()
    return sorted(df["family"].unique().tolist())


@app.get("/api/stores")
def get_stores():
    """Return sorted list of all store numbers."""
    df = get_data()
    return sorted(df["store_nbr"].unique().tolist())


@app.get("/api/inventory")
def get_inventory(
    lead_time: int = Query(default=7, ge=1, le=60, description="Supplier lead time in days"),
    service_level: float = Query(default=1.65, ge=1.0, le=3.0, description="Z-score for service level"),
):
    """
    Return inventory status for every product family.

    Each record includes: family, current_stock, avg_daily_sales,
    std_daily_sales, safety_stock, reorder_point, status.
    """
    df = get_data()

    # Aggregate sales stats per family
    sales_stats = (
        df.groupby("family")["sales"]
        .agg(avg_daily_sales="mean", std_daily_sales="std")
        .reset_index()
    )
    sales_stats["std_daily_sales"] = sales_stats["std_daily_sales"].fillna(0)

    sales_stats["safety_stock"] = sales_stats.apply(
        lambda r: calculate_safety_stock(r["std_daily_sales"], lead_time, service_level),
        axis=1,
    )
    sales_stats["reorder_point"] = sales_stats.apply(
        lambda r: calculate_reorder_point(r["avg_daily_sales"], lead_time, r["safety_stock"]),
        axis=1,
    )

    # One stock value per family (take first occurrence)
    stock_df = df[["family", "current_stock"]].drop_duplicates("family")
    inventory_df = stock_df.merge(sales_stats, on="family")
    inventory_df = get_inventory_status(inventory_df)

    # Round floats for clean JSON
    for col in ["avg_daily_sales", "std_daily_sales", "safety_stock", "reorder_point"]:
        inventory_df[col] = inventory_df[col].round(2)

    return inventory_df.to_dict(orient="records")


@app.get("/api/forecast")
def get_forecast(
    family: str = Query(..., description="Product family name"),
    store: int = Query(..., description="Store number"),
):
    """
    Return a 7-day sales forecast for the given family + store combination.
    Uses the latest available row's features to run the LightGBM model.
    """
    df = get_data()

    prod_data = df[(df["family"] == family) & (df["store_nbr"] == store)].sort_values("date")
    if prod_data.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No data for family='{family}' store={store}.",
        )

    try:
        # predict_sales() handles both encoding (encode_categoricals)
        # and feature selection (selected_features) internally — do NOT
        # call model.predict() directly here or categoricals won't be encoded.
        latest = prod_data.tail(1)
        predicted_val = float(predict_sales(latest).iloc[0])

        # Historical sales (last 30 days for context)
        history = prod_data.tail(30)[["date", "sales"]].copy()
        history["date"] = history["date"].dt.strftime("%Y-%m-%d")

        future_dates = generate_forecast_dates(str(prod_data["date"].max().date()), horizon=7)
        forecast = [
            {"date": d.strftime("%Y-%m-%d"), "predicted_sales": round(predicted_val, 2)}
            for d in future_dates
        ]

        return {
            "family": family,
            "store": store,
            "predicted_daily_sales": round(predicted_val, 2),
            "horizon_days": 7,
            "history": history.to_dict(orient="records"),
            "forecast": forecast,
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Forecast error: {exc}")


@app.get("/api/order")
def get_order_recommendation(
    family: str = Query(..., description="Product family name"),
    store: int = Query(..., description="Store number"),
    lead_time: int = Query(default=7, ge=1, le=60, description="Lead time in days"),
    review_period: int = Query(default=7, ge=1, le=60, description="Review period in days"),
):
    """
    Return an order quantity recommendation for the given family + store.
    """
    df = get_data()

    prod_data = df[(df["family"] == family) & (df["store_nbr"] == store)]
    if prod_data.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No data for family='{family}' store={store}.",
        )

    avg_sales = float(prod_data["sales"].mean())
    std_sales = float(prod_data["sales"].std())
    current_stock = float(prod_data["current_stock"].iloc[0])

    safety_stock = calculate_safety_stock(std_sales, lead_time)
    reorder_point = calculate_reorder_point(avg_sales, lead_time, safety_stock)
    rec_qty = recommend_order_quantity(
        avg_daily_sales=avg_sales,
        lead_time_days=lead_time,
        review_period_days=review_period,
        safety_stock=safety_stock,
        current_stock=current_stock,
    )

    return {
        "family": family,
        "store": store,
        "avg_daily_sales": round(avg_sales, 2),
        "std_daily_sales": round(std_sales, 2),
        "current_stock": round(current_stock, 2),
        "safety_stock": round(safety_stock, 2),
        "reorder_point": round(reorder_point, 2),
        "lead_time_days": lead_time,
        "review_period_days": review_period,
        "recommended_order_qty": round(rec_qty, 2),
    }
