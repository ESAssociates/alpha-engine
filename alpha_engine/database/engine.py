"""Engine and session management.

A single engine per process; sessions produced by a factory so that
pipeline components never share sessions across threads.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from alpha_engine.config import get_settings
from alpha_engine.database.models import Base


@lru_cache(maxsize=1)
def get_engine(database_url: str | None = None) -> Engine:
    """Create (or return cached) SQLAlchemy engine.

    Args:
        database_url: Override for tests; defaults to ``AppSettings.database_url``.
    """
    url = database_url or get_settings().database_url
    if url.startswith("sqlite"):
        # Ensure parent directory exists for file-based sqlite.
        db_path = url.replace("sqlite:///", "")
        if db_path and db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return create_engine(url, pool_pre_ping=True, future=True)


def get_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    """Return a session factory bound to the given (or default) engine."""
    return sessionmaker(bind=engine or get_engine(), expire_on_commit=False, future=True)


def init_db(engine: Engine | None = None) -> None:
    """Create all tables. Idempotent; safe to call at startup."""
    Base.metadata.create_all(engine or get_engine())
