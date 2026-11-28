FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install PyTorch (CPU wheel by default to keep image compact; override TORCH_INDEX_URL for CUDA)
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
RUN pip install --no-cache-dir torch torchvision --index-url "${TORCH_INDEX_URL}"

COPY requirements-backend.txt .
RUN pip install --no-cache-dir -r requirements-backend.txt

# Copy only the minimal inference code and static metadata
COPY backend/ ./backend/
COPY src/__init__.py ./src/__init__.py
COPY src/models.py ./src/models.py
COPY src/utils.py ./src/utils.py
COPY configs/species_names.json ./configs/species_names.json
COPY artifacts/splits/class_mapping.json ./artifacts/splits/class_mapping.json

# Create mount points for model checkpoints and optional benchmark/sample assets
RUN mkdir -p /app/models /app/ood_v2/models /app/results /app/data/processed

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)" || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
