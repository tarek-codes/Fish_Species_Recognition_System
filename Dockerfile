FROM python:3.11-slim

WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app/ ./app/
COPY configs/species_names.json ./configs/species_names.json
COPY models/ ./models/

# Optional: download ONNX model at build time if MODEL_URL is passed
ARG MODEL_URL=""
RUN if [ -n "$MODEL_URL" ]; then \
      python -c "import urllib.request; urllib.request.urlretrieve('$MODEL_URL', 'models/fishlens_model.onnx')"; \
    fi

EXPOSE 8501

CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
