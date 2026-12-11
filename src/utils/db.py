# src/utils/db.py
"""Подключение к PostgreSQL — единая точка для ноутбуков, ETL-пайплайна и API.

URL берётся из переменной окружения DATABASE_URL (её подставляет
docker-compose для сервисов api и etl). Дефолт — для локальной отладки
вне Docker (postgres:postgres на localhost, база ml_projects).
"""
import os

from sqlalchemy import create_engine, text

_DEFAULT_URL = "postgresql+psycopg2://postgres:postgres@localhost:5432/ml_projects"


def get_database_url() -> str:
    """DATABASE_URL из окружения; без неё — дефолт локальной отладки."""
    return os.environ.get("DATABASE_URL", _DEFAULT_URL)


def get_engine(echo: bool = False):
    """Создаёт SQLAlchemy engine. Подключение ленивое — открывается
    при первом запросе. pool_pre_ping переподнимает простаивающие
    соединения (важно для долгих сессий обучения в etl)."""
    return create_engine(get_database_url(), echo=echo, pool_pre_ping=True)


def check_connection() -> str:
    """Смоук-тест: версия сервера или исключение, если БД недоступна."""
    with get_engine().connect() as conn:
        return str(conn.execute(text("SELECT version();")).scalar())
