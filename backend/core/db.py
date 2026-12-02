"""SQLAlchemy engine/session setup."""
import os
from collections.abc import Iterator
from contextlib import contextmanager
from urllib.parse import urlsplit

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import NullPool

from core.config import get_settings


class Base(DeclarativeBase):
    pass


def _make_engine(url: str, connect_timeout: int = 3):
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    elif url.startswith("postgresql"):
        connect_args: dict = {"connect_timeout": connect_timeout}  # report an unreachable database quickly
        if "-pooler." in (urlsplit(url).hostname or ""):
            # Neon's pooled endpoint is PgBouncer in transaction mode: a server-side prepared statement can land on a
            # different backend connection, so psycopg must never prepare.
            connect_args["prepare_threshold"] = None
        kwargs["connect_args"] = connect_args
        if os.getenv("VERCEL"):
            # serverless functions are frozen between requests: idle pooled connections would just go stale
            kwargs["poolclass"] = NullPool
    eng = create_engine(url, **kwargs)
    if url.startswith("sqlite"):  # make ON DELETE CASCADE / SET NULL work in tests

        @event.listens_for(eng, "connect")
        def _fk_on(dbapi_conn, _):
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

    return eng


engine = _make_engine(get_settings().database_url, get_settings().db_connect_timeout)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope for the worker/scripts."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
