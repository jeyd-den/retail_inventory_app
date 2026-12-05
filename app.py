import os
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from forecast import predict_sales, generate_forecast_dates
from inventory import (
    calculate_reorder_point,
    calculate_safety_stock,
    get_inventory_status,
    recommend_order_quantity
)

BASE_DIR = Path(__file__).resolve().parent

# Page Configuration
st.set_page_config(page_title="Retail Inventory Manager", layout="wide")

st.title("📦 Retail Inventory & Sales Forecasting")
st.markdown("Welcome to the Retail Inventory App. Manage your stock levels and predict future sales using ML.")

# Load Data
@st.cache_data
def load_data():
    full_path = BASE_DIR / "data" / "featured_data.csv"
    deploy_path = BASE_DIR / "data" / "featured_data_deploy.csv"
    if full_path.exists() and full_path.stat().st_size > 1024 and not os.getenv("USE_DEPLOY_DATA"):
        data_path = full_path
    elif deploy_path.exists():
        data_path = deploy_path
    else:
        raise FileNotFoundError(f"Dataset not found at {full_path} or {deploy_path}")
    df = pd.read_csv(data_path)
    df['date'] = pd.to_datetime(df['date'])
    if 'current_stock' not in df.columns:
        rng = np.random.default_rng(seed=42)
        keys = df[['store_nbr', 'family']].drop_duplicates()
        keys['current_stock'] = rng.integers(0, 100, size=len(keys))
        df = df.merge(keys, on=['store_nbr', 'family'], how='left')
    return df

try:
    data = load_data()
except FileNotFoundError:
    st.error("Data file 'data/featured_data.csv' not found. Please ensure the data is in the correct folder.")
    st.stop()

# Sidebar Navigation
page = st.sidebar.selectbox("Navigation", ["Inventory Dashboard", "Sales Forecasting", "Order Recommendations"])

if page == "Inventory Dashboard":
    st.header("Inventory Status")

    # Simulate current stock levels since featured_data.csv is mostly historical
    if 'current_stock' not in data.columns:
        np.random.seed(42)
        unique_families = data['family'].unique()
        stock_map = {fam: np.random.randint(0, 100) for fam in unique_families}
        data['current_stock'] = data['family'].map(stock_map)

    # Parameters for reorder points
    st.sidebar.subheader("Reorder Parameters")
    lead_time = st.sidebar.slider("Supplier Lead Time (Days)", 1, 30, 7)
    service_level = st.sidebar.slider("Service Level (Z-score)", 1.0, 3.0, 1.65, 0.05)

    # Calculate reorder points for each product family
    sales_stats = data.groupby('family')['sales'].agg(['mean', 'std']).reset_index()
    sales_stats.columns = ['family', 'avg_daily_sales', 'std_daily_sales']

    sales_stats['safety_stock'] = sales_stats.apply(
        lambda row: calculate_safety_stock(row['std_daily_sales'], lead_time, service_level), axis=1
    )
    sales_stats['reorder_point'] = sales_stats.apply(
        lambda row: calculate_reorder_point(row['avg_daily_sales'], lead_time, row['safety_stock']), axis=1
    )

    # Merge stock data
    inventory_df = data[['family', 'current_stock']].drop_duplicates('family')
    inventory_df = inventory_df.merge(sales_stats, on='family')

    # Classify status
    inventory_df = get_inventory_status(inventory_df)

    # Summary Metrics
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Families", len(inventory_df))
    col2.metric("Reorder Required", len(inventory_df[inventory_df['status'] == 'Reorder']))
    col3.metric("Critical Stock", len(inventory_df[inventory_df['status'] == 'Critical']))

    # Display Table
    st.subheader("Product Family Stock Levels")
    st.dataframe(inventory_df[['family', 'current_stock', 'reorder_point', 'status']], use_container_width=True)

    # Visualization
    fig = px.bar(inventory_df, x='family', y='current_stock', color='status',
                 color_discrete_map={'OK': 'green', 'Reorder': 'orange', 'Critical': 'red'},
                 title="Current Stock Levels by Product Family")
    st.plotly_chart(fig, use_container_width=True)

elif page == "Sales Forecasting":
    st.header("Sales Forecasting")

    col1, col2 = st.columns(2)
    with col1:
        family = st.selectbox("Select Product Family", data['family'].unique())
    with col2:
        store = st.selectbox("Select Store", data['store_nbr'].unique())

    # Filter data for selected family and store
    prod_data = data[(data['family'] == family) & (data['store_nbr'] == store)].sort_values('date')

    if prod_data.empty:
        st.warning("No data found for this store and product family combination.")
    else:
        # Run Prediction
        with st.spinner("Generating forecast..."):
            try:
                # Use the latest record for the product to predict future sales
                latest_record = prod_data.tail(1)
                prediction = predict_sales(latest_record)
                predicted_val = prediction.iloc[0]

                # Generate future dates
                future_dates = generate_forecast_dates(str(prod_data['date'].max()), 7)

                # Create forecast dataframe
                forecast_df = pd.DataFrame({
                    'date': future_dates,
                    'predicted_sales': [predicted_val] * 7 # Simple projection for demo
                })

                # Plot
                st.subheader(f"Forecast for {family} at Store {store}")
                fig = px.line(forecast_df, x='date', y='predicted_sales', title="7-Day Sales Projection")
                st.plotly_chart(fig, use_container_width=True)

                st.success(f"Predicted daily sales for the next 7 days: {predicted_val:.2f} units")

            except Exception as e:
                st.error(f"Error generating forecast: {e}")

elif page == "Order Recommendations":
    st.header("Order Recommendations")

    col1, col2 = st.columns(2)
    with col1:
        family = st.selectbox("Select Product Family", data['family'].unique())
    with col2:
        store = st.selectbox("Select Store", data['store_nbr'].unique())

    # Get product data
    prod_data = data[(data['family'] == family) & (data['store_nbr'] == store)]

    if prod_data.empty:
        st.warning("No data found for this store and product family combination.")
    else:
        avg_sales = prod_data['sales'].mean()
        current_stock = data[(data['family'] == family) & (data['store_nbr'] == store)]['current_stock'].iloc[0] if 'current_stock' in data.columns else 0

        # Parameters
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            lead_time = st.number_input("Lead Time (Days)", value=7)
        with p_col2:
            review_period = st.number_input("Review Period (Days)", value=7)

        # Calculate safety stock
        std_sales = prod_data['sales'].std()
        safety_stock = calculate_safety_stock(std_sales, lead_time)

        # Recommend order quantity
        rec_qty = recommend_order_quantity(
            avg_daily_sales=avg_sales,
            lead_time_days=lead_time,
            review_period_days=review_period,
            safety_stock=safety_stock,
            current_stock=current_stock
        )

        st.divider()
        st.subheader("Recommendation")
        st.metric("Recommended Order Quantity", f"{rec_qty:.2f} units")

        st.info(f"Calculation based on average daily sales of {avg_sales:.2f} and safety stock of {safety_stock:.2f}.")
