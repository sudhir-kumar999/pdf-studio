# Multi-stage Dockerfile for Hugging Face Spaces (port 7860) — Single Docker Space
FROM node:20-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
ARG VITE_API_URL=""
ENV VITE_API_URL=${VITE_API_URL}
RUN npm run build

FROM python:3.15-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-hin \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    fonts-noto-core \
    fonts-noto-extra \
    && rm -rf /var/lib/apt/lists/*

# Detect real tessdata path at build time, verify eng+hin languages, and fail fast if missing
RUN TESS_DIR=$(find /usr/share/tesseract-ocr -name tessdata -type d | head -n 1) && \
    echo "Detected tessdata directory: ${TESS_DIR}" && \
    test -n "${TESS_DIR}" && \
    ln -sfn "${TESS_DIR}" /usr/share/tessdata && \
    TESSDATA_PREFIX=/usr/share/tessdata tesseract --list-langs | grep -qx eng && \
    TESSDATA_PREFIX=/usr/share/tessdata tesseract --list-langs | grep -qx hin

ENV TESSDATA_PREFIX=/usr/share/tessdata

# Create dedicated non-root user (UID 1000) and app directory
RUN useradd -m -u 1000 -s /usr/sbin/nologin user \
    && mkdir -p /home/user/app/tmp /home/user/.u2net \
    && chown -R 1000:1000 /home/user

WORKDIR /home/user/app

COPY --chown=1000:1000 backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r ./backend/requirements.txt

COPY --chown=1000:1000 backend/ ./backend/
COPY --chown=1000:1000 --from=frontend-build /app/frontend/dist ./frontend/dist/

RUN chmod 700 /home/user/app/tmp \
    && chmod 755 /home/user/.u2net

USER 1000

EXPOSE 7860
ENV PYTHONPATH=/home/user/app
ENV PDF_STUDIO_TMP_DIR=/home/user/app/tmp
ENV PDF_STUDIO_STATIC_DIR=/home/user/app/frontend/dist
ENV PDF_STUDIO_PRODUCTION=true
ENV U2NET_HOME=/home/user/.u2net

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
