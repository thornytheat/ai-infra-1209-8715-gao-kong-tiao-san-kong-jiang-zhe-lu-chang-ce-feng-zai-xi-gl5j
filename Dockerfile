FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    DROPZONE_DB_PATH=/tmp/dropzone_pad_rank.sqlite3 \
    DROPZONE_CONFIG_DIR=/app/configs \
    DROPZONE_SAMPLE_DIR=/app/sample_data \
    DROPZONE_EXPORT_DIR=/tmp/dropzone_exports

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY configs ./configs
COPY sample_data ./sample_data
COPY tests ./tests

EXPOSE 8000

CMD ["python3", "-m", "dropzone_pad_rank.server", "--host", "0.0.0.0", "--port", "8000"]
