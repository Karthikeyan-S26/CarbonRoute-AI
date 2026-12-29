# Hugging Face Spaces (Docker SDK) — CarbonRoute-AI Flask backend
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

# Minimal system libraries for numpy/scipy/pandas/torch and DejaVu fonts for the rupee symbol in PDF reports
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    libglib2.0-0 \
    libx11-6 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install CPU-only PyTorch first so pip does not pull large CUDA wheels on free CPU Spaces.
# torch-geometric is pure Python here; agent_ppo.py falls back to a pure-PyTorch GCN if PyG is absent.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

# Copy the full project, including the trained model/gcn_ppo.pt weights
COPY . .

EXPOSE 7860

# Single worker keeps the in-memory simulation state consistent across requests.
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 120 app:app"]
