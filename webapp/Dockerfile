FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "flask>=3.0" \
    "gunicorn>=22.0" \
    pillow \
    joblib \
    numpy \
    opencv-python-headless \
    "scikit-learn==1.6.1" \
    "tensorflow-cpu==2.21.0"

COPY . .

ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 120 app:app"]
