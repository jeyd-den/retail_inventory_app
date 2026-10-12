
import streamlit as st

st.set_page_config(
    page_title="Retail Inventory Forecasting",
    page_icon="📦",
    layout="wide"
)

st.title("Retail Sales Forecasting & Inventory Management")

st.write(
    "Forecast sales for the next 7 days and use the results "
    "to support inventory replenishment decisions."
)

st.info(
    "Welcome! Your dashboard interface is ready. "
    "Next, we will connect your trained LightGBM model."
)

st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Forecast Horizon", "7 days")
col2.metric("ML Model", "LightGBM")
col3.metric("Project Status", "Setup")
