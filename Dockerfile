# Image tunggal untuk Hugging Face Spaces (port 7860, non-root UID 1000) & Cloud Run / Docker (PORT env)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    MODEL_DEVICE=cpu \
    MODEL_WEIGHTS=/app/models/best.pt \
    MODEL_METADATA_PATH=/app/models/model_metadata.json \
    PRICE_STORAGE_BACKEND=auto \
    PRICE_CACHE_PATH=/tmp/price_cache.json \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch CPU-only agar ukuran image ringan & cepat cold-start
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.8.0+cpu \
        torchvision==0.23.0+cpu && \
    pip install ultralytics==8.3.205 pillow pyyaml

COPY requirements-app.txt /app/requirements-app.txt
RUN pip install -r /app/requirements-app.txt

COPY app /app/app
COPY models /app/models

# Pastikan direktori kerja dapat dibaca user non-root (UID 1000 di Hugging Face Spaces)
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
