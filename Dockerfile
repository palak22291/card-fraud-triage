FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. Install lightweight PyTorch-free dependencies first (enables Docker layer caching)
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# 2. Copy only runtime code, frozen configs, and inference models
COPY src/ ./src/
COPY api/ ./api/
COPY configs/ ./configs/
COPY models/best_gmm.joblib ./models/best_gmm.joblib
COPY models/scaler.joblib ./models/scaler.joblib
COPY models/scaler_dedup.joblib ./models/scaler_dedup.joblib
COPY models/best_autoencoder.onnx ./models/best_autoencoder.onnx

EXPOSE 8000

# Uses Render's dynamic $PORT in the cloud, or defaults to 8000 locally
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]