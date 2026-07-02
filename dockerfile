FROM python:3.13-slim

# System dependencies:
# - git: required at runtime by GitPython/ingest.py (clones repos)
# - build-essential + gcc: some packages (e.g. onnxruntime deps, tokenizers) need to compile
# - curl: handy for healthchecks / debugging
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (separate layer = better Docker cache on rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the backend source
COPY . .

# Railway injects $PORT at runtime — don't hardcode 8000 in the CMD
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]