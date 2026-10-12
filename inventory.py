"""
inventory.py — Inventory management and reorder point calculations.
"""

import pandas as pd
import numpy as np


def calculate_reorder_point(
    avg_daily_sales: float,
    lead_time_days: int,
    safety_stock: float = 0.0,
) -> float:
    """
    Calculate the reorder point for a product.

    Reorder Point = (Average Daily Sales × Lead Time) + Safety Stock

    Args:
        avg_daily_sales: Average units sold per day.
        lead_time_days: Supplier lead time in days.
        safety_stock: Buffer stock to account for demand variability.

    Returns:
        Reorder point (units).
    """
    return (avg_daily_sales * lead_time_days) + safety_stock


def calculate_safety_stock(
    std_daily_sales: float,
    lead_time_days: int,
    service_level_z: float = 1.65,  # ~95% service level
) -> float:
    """
    Calculate safety stock using the standard deviation method.

    Safety Stock = Z × σ_demand × √(Lead Time)

    Args:
        std_daily_sales: Standard deviation of daily sales.
        lead_time_days: Supplier lead time in days.
        service_level_z: Z-score for desired service level.

    Returns:
        Safety stock quantity.
    """
    return service_level_z * std_daily_sales * np.sqrt(lead_time_days)


def get_inventory_status(
    df: pd.DataFrame,
    current_stock_col: str = "current_stock",
    reorder_point_col: str = "reorder_point",
) -> pd.DataFrame:
    """
    Classify each product's inventory status.

    Args:
        df: DataFrame with current stock and reorder point columns.
        current_stock_col: Column name for current stock levels.
        reorder_point_col: Column name for reorder points.

    Returns:
        DataFrame with an added 'status' column:
          - 'OK'      : Stock above reorder point.
          - 'Reorder' : Stock at or below reorder point.
          - 'Critical': Stock at zero or negative.
    """
    df = df.copy()

    def _classify(row):
        stock = row[current_stock_col]
        rop = row[reorder_point_col]
        if stock <= 0:
            return "Critical"
        elif stock <= rop:
            return "Reorder"
        else:
            return "OK"

    df["status"] = df.apply(_classify, axis=1)
    return df


def recommend_order_quantity(
    avg_daily_sales: float,
    lead_time_days: int,
    review_period_days: int = 7,
    safety_stock: float = 0.0,
    current_stock: float = 0.0,
) -> float:
    """
    Recommend an order quantity using the Order-Up-To model.

    Order Qty = (avg_daily_sales × (lead_time + review_period)) + safety_stock − current_stock

    Args:
        avg_daily_sales: Average units sold per day.
        lead_time_days: Supplier lead time in days.
        review_period_days: How often inventory is reviewed.
        safety_stock: Safety stock buffer.
        current_stock: Current on-hand inventory.

    Returns:
        Recommended order quantity (≥ 0).
    """
    order_up_to = (avg_daily_sales * (lead_time_days + review_period_days)) + safety_stock
    order_qty = order_up_to - current_stock
    return max(order_qty, 0.0)
