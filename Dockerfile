# ---- Базовый образ: один для etl и api ----
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Зависимости копируем отдельно — кэш слоёв Docker: код меняется чаще, чем requirements
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt -r requirements.txt

# Код и модули (папка artifacts монтируется томом, не копируется)
COPY src/ ./src/
COPY api/ ./api/

# По умолчанию — API. Сервис etl в docker-compose переопределяет command.
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
