FROM python:3.11-slim

# LightGBM requires OpenMP runtime (libgomp1)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py forecast.py inventory.py app.py ./
COPY frontend/ ./frontend/
COPY models/ ./models/
COPY data/featured_data_deploy.csv.gz ./data/

# Hugging Face Spaces uses port 7860; Render/Railway override via $PORT
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860}"]
