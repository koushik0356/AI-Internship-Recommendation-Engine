from __future__ import annotations

import typing as t
from sqlalchemy import create_engine, text, event
from sqlalchemy.orm import sessionmaker, scoped_session, DeclarativeBase


class Base(DeclarativeBase):
    pass


engine = None  # type: ignore[var-annotated]
session_factory = None  # type: ignore[var-annotated]
db_session = None  # type: ignore[var-annotated]


def init_db(database_url: str, schema: str | None = None, db_user: str | None = None) -> None:
    global engine, session_factory, db_session
    engine = create_engine(database_url, pool_pre_ping=True)

    # Ensure schema exists and set search_path if a schema is specified
    if schema:
        with engine.begin() as conn:
            # Create schema if missing; try to set ownership to db_user if provided
            if db_user:
                conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}" AUTHORIZATION "{db_user}"'))
            else:
                conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
            # Set default search_path for this connection
            conn.execute(text(f'SET search_path TO "{schema}"'))

        @event.listens_for(engine, "connect")
        def set_search_path(dbapi_connection, connection_record):  # pragma: no cover
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute(f'SET search_path TO "{schema}"')
            finally:
                cursor.close()

    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    db_session = scoped_session(session_factory)


def get_session():
    return db_session
