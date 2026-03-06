FROM python:3.13-slim

# System deps for lxml, Pillow, etc.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libxml2-dev \
        libxslt1-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the embedding model so it's baked into the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Copy application code
COPY src/ src/
COPY api.py .

# Default working directory for LightRAG data (mount EFS here in production)
RUN mkdir -p /data/lightrag_working /data/parser_output
ENV WORKING_DIR=/data/lightrag_working
ENV PARSER_OUTPUT_DIR=/data/parser_output
ENV ENABLE_MINERU=false

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
