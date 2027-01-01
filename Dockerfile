FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir numpy fastapi uvicorn pydantic pypdf httpx

COPY src ./src
COPY data ./data
COPY benchmarks ./benchmarks

RUN python -m src.ingest

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
