"""
database.py – PostgreSQL connection pool using psycopg2.

Keeps a single connection pool for the application lifetime.
All queries use parameterised statements to prevent SQL injection.
"""

import logging
from contextlib import contextmanager
from typing import Generator

import psycopg2
from psycopg2 import pool
from psycopg2.extras import RealDictCursor

from backend.config import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()

# Module-level connection pool (initialised lazily on first use)
_pool: pool.ThreadedConnectionPool | None = None


def _get_pool() -> pool.ThreadedConnectionPool:
    global _pool
    if _pool is None or _pool.closed:
        try:
            _pool = pool.ThreadedConnectionPool(
                minconn=1,
                maxconn=10,
                dsn=settings.DATABASE_URL,
            )
            logger.info("PostgreSQL connection pool created.")
        except Exception as exc:
            logger.error("Failed to create connection pool: %s", exc)
            raise
    return _pool


@contextmanager
def get_db() -> Generator:
    """Yield a psycopg2 connection from the pool; auto-commit on success."""
    conn_pool = _get_pool()
    conn = conn_pool.getconn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn_pool.putconn(conn)


def check_db_connection() -> str:
    """Return 'connected' or 'unavailable'."""
    try:
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return "connected"
    except Exception as exc:
        logger.warning("DB health check failed: %s", exc)
        return "unavailable"
