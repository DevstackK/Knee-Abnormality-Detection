FROM python:3.12-slim AS api

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY api ./api
COPY scripts ./scripts
COPY data/raw/*.csv ./data/raw/

FROM node:20-bookworm-slim AS web
WORKDIR /web
COPY package.json package-lock.json* ./
RUN npm install
COPY index.html tsconfig.json vite.config.ts ./
COPY src ./src
COPY hero-radiology.png ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --from=api /app /app
COPY --from=web /web/dist /app/static
ENV RSNA_DATA_DIR=/app/data/raw
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
