FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 libgl1 tesseract-ocr tesseract-ocr-rus \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY app.py catalog.py requests_store.py pdf_analyze.py archive.py \
     archive_index.py clip_extract.py result_codes.py export_package.py geo_search.py \
      detect_video.py gigachat_client.py reports_db.py export_response.py \
     index.html ./
COPY static ./static
COPY fixtures ./fixtures
COPY tests ./tests
COPY scripts ./scripts
COPY models ./models
COPY data/cameras.json data/archive.json data/archive_sources.json data/archive_index.json ./data/

RUN mkdir -p /app/data/uploads/requests /app/data/training

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
