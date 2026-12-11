
FROM python:3.12-slim

# Environment settings
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PROJECT_ROOT=/app \
    PYTHONPATH=/app/dags

WORKDIR /app

# Install only the dependencies required by inference
COPY requirements-ml.txt requirements-api.txt ./

RUN pip install --no-cache-dir \
    -r requirements-ml.txt \
    -r requirements-api.txt

# Copy application and shared feature engineering
COPY api/ ./api/

COPY dags/pipeline_logic.py \
     dags/ml_pipeline_logic.py \
     ./dags/

# Run as non-root user
RUN useradd --create-home --uid 10001 appuser

USER appuser

EXPOSE 8000

# Container health check
HEALTHCHECK --interval=30s \
    --timeout=5s \
    --start-period=15s \
    --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "api.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1"]
