# 📦 Retail Inventory & Sales Forecasting App

A Streamlit web app for retail inventory management and ML-based sales forecasting using a trained LightGBM model.

---

## 📁 Project Structure

```
retail_inventory_app/
├── app.py                  # Main Streamlit application
├── forecast.py             # LightGBM forecasting logic
├── inventory.py            # Inventory calculations (reorder, safety stock)
├── requirements.txt        # Python dependencies
├── data/
│   └── featured_data.csv   # Pre-processed historical sales data
└── models/
    ├── final_lgb_model.txt  # Trained LightGBM model
    └── feature_config.json  # Feature list & category encodings
```

---

## ⚙️ Requirements

- **Python** 3.9 or higher
- A terminal / command prompt

---

## 🚀 Setup & Run

### 1. Clone or download the project

```bash
cd retail_inventory_app
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

| Platform | Command |
|---|---|
| macOS / Linux | `source .venv/bin/activate` |
| Windows (CMD) | `.venv\Scripts\activate.bat` |
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4a. Run the Streamlit app

```bash
streamlit run app.py
```

The Streamlit app opens at **http://localhost:8501**.

### 4b. Run the custom HTML frontend (recommended)

The custom frontend requires two processes running at the same time — open **two terminals**.

**Terminal 1 — Start the FastAPI backend:**
```bash
uvicorn api:app --reload --port 8000
```

**Terminal 2 — Open the dashboard:**

Option A: Let the API serve it automatically — just visit **http://localhost:8000** in your browser.

Option B: Open the file directly:
```bash
open frontend/index.html        # macOS
start frontend/index.html       # Windows
xdg-open frontend/index.html   # Linux
```

> The HTML dashboard will be fully functional as long as the FastAPI server is running on port 8000.

---

## 🌐 Deploy for a Permanent Link (For Presentations)

If you want a **permanent 24/7 HTTPS link** you can paste into PowerPoint (so your professor can open it anytime even when your laptop is off), deploy the app to **Render** or **Hugging Face Spaces** (both have free tiers):

### Step 1 — Push the deploy-ready code to GitHub
> `data/featured_data.csv` (643 MB) is too large for GitHub, so the app automatically falls back to the compact 9.1 MB `data/featured_data_deploy.csv.gz` (latest 90 days, all 54 stores & 33 families) when deployed.

```bash
cd /Users/mac/Desktop/retail_inventory_app
git rm --cached data/featured_data.csv
git add .
git commit -m "Prepare app for cloud deployment"
git push origin main
```

### Step 2 — Choose a free host

#### Option A: Render.com (Connects directly to GitHub)
1. Go to [render.com](https://render.com) → **New +** → **Blueprint** (or **Web Service**).
2. Connect your GitHub repo (`jeyd-den/retail_inventory_app`).
3. Render automatically reads `render.yaml` (`uvicorn api:app --host 0.0.0.0 --port $PORT`).
4. Click **Deploy** — you get a permanent URL like `https://retail-inventory-app.onrender.com` to paste into your slides.

#### Option B: Hugging Face Spaces (Recommended if you want no sleep timeout & 16 GB RAM)
1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose **Docker** → **Blank**, give it a name (e.g. `smartstock-ai`), and create the Space.
3. Upload or push the repository files (`Dockerfile`, `api.py`, `forecast.py`, `inventory.py`, `app.py`, `requirements.txt`, `frontend/`, `models/`, `data/featured_data_deploy.csv.gz`).
4. Once built, your permanent link is `https://<your-username>-smartstock-ai.hf.space`.

---

## 📊 App Pages

| Page | Description |
|---|---|
| **Inventory Dashboard** | View current stock levels, reorder points, and status (OK / Reorder / Critical) for each product family |
| **Sales Forecasting** | Generate a 7-day sales forecast for a selected store + product family using the LightGBM model |
| **Order Recommendations** | Calculate the recommended order quantity based on average sales, safety stock, and lead time |

---

## 🖥️ Frontend Architecture

There are **two ways** to run the UI:

| Mode | Entry Point | URL |
|---|---|---|
| Streamlit app | `streamlit run app.py` | `http://localhost:8501` |
| Custom HTML dashboard | `uvicorn api:app --reload --port 8000` | `http://localhost:8000` |

The custom dashboard (`frontend/index.html`) is a single-page app built with vanilla JS and Chart.js. It calls the FastAPI backend (`api.py`) for all data and renders interactive charts, tables, and KPI cards.

```
frontend/
└── index.html   ← Full SPA dashboard (no build step needed)

api.py           ← FastAPI REST backend
  GET /health
  GET /api/families
  GET /api/stores
  GET /api/inventory
  GET /api/forecast
  GET /api/order
```

---

## 🧠 Model Details

| Property | Value |
|---|---|
| Model Type | LightGBM (Gradient Boosted Trees) |
| Target | `sales` (units per day) |
| Forecast Horizon | 7 days |
| Number of Features | 23 |
| Key Features | Sales lags (16/21/28/30 days), promotion lag, day/month/year, oil price, store metadata |

---

## 🛠️ Configuration

The file `models/feature_config.json` controls:
- Which features the model uses (`selected_features`)
- Categorical encoding maps (`category_maps`)
- Forecast horizon (`forecast_horizon_days: 7`)

If you retrain the model, update this config to match the new feature set.

---

## ❗ Troubleshooting

**"Data file not found" error**
> Make sure `data/featured_data.csv` exists in the project root. The app cannot run without it.

**Forecast error on the Sales Forecasting page**
> Ensure the selected store + product family combination exists in the dataset. Not all combinations are valid.

**Slow first load**
> The LightGBM model is cached in memory after the first prediction — subsequent forecasts will be instant.
