# USE BOOKWORM (Debian 12) - Native support for SQLite > 3.35 and Qdrant
FROM python:3.10-slim

# 1. Setup User
RUN groupadd --system appuser && \
    useradd --system --gid appuser --create-home --home-dir /home/appuser appuser

# 2. Install System Dependencies
# Kept your OCR tools and added libgl1/libglib2.0-0 which are strictly required for PyMuPDF image extraction
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    libffi-dev \
    libssl-dev \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-deu \
    libgl1 \
    libglib2.0-0 \
    libsm6 libxext6 libxrender-dev \
    curl gnupg \
    python3-dev && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 3. Install Python Dependencies
COPY --chown=appuser:appuser requirements.txt ./requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 4. Copy Application Code
COPY --chown=appuser:appuser . .

# 5. Create Directories
# CHANGED: Removed the old FAISS paths. Kept your professor/shared docs, uploaded images, and vision data paths.
RUN mkdir -p /app/documents/professor_docs \
             /app/documents/shared_docs \
             /tmp/uploaded_chat_images \
             /app/extracted_images \
             /app/data/images && \
    chown -R appuser:appuser /app/documents /tmp/uploaded_chat_images /app/extracted_images /app/data && \
    touch /app/users.json && \
    chown appuser:appuser /app/users.json

USER appuser

# 6. Environment Defaults
ENV OLLAMA_HOST="http://ollama:11434"
ENV MODEL="gemma4:31b"
ENV TEXT_EMBEDDING_MODEL="qwen3-embedding:8b"
ENV UI_LANG="en"
ENV PERSISTENT_EXTRACTED_IMAGES_DIR="/app/extracted_images"
ENV USERS_FILE="/app/users.json"

EXPOSE 8501 8502

# CHANGED: Default command now points to main.py instead of chatbot.py
CMD ["streamlit", "run", "main.py", "--server.port", "8501", "--server.address", "0.0.0.0"]