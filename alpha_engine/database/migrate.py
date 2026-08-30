"""Additive schema migration for long-lived databases.

``create_all`` creates missing tables but never alters existing ones, so
a database that has been accumulating in the Actions cache for weeks
would break the moment a model gains a column. This module adds missing
columns in place.

Deliberately additive only: it never drops or rewrites anything, so a
bad deploy cannot destroy trade history.
"""

from __future__ import annotations

from sqlalchemy import Engine, inspect, text

from alpha_engine.core.logging import get_logger
from alpha_engine.database.models import Base

log = get_logger(__name__)

# SQLAlchemy type -> SQL literal for ALTER TABLE, per dialect.
_SQL_TYPES = {
    "FLOAT": "FLOAT",
    "INTEGER": "INTEGER",
    "BIGINT": "BIGINT",
    "TEXT": "TEXT",
    "BOOLEAN": "BOOLEAN",
}


def ensure_columns(engine: Engine) -> list[str]:
    """Add any model columns missing from existing tables.

    Returns:
        Names of columns added, as "table.column" strings.
    """
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    added: list[str] = []

    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in existing_tables:
                continue  # create_all will handle it
            present = {c["name"] for c in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in present:
                    continue
                type_name = str(column.type).split("(")[0].upper()
                sql_type = _SQL_TYPES.get(type_name)
                if sql_type is None:
                    sql_type = str(column.type)
                default = ""
                if column.default is not None and getattr(column.default, "arg", None) is not None:
                    arg = column.default.arg
                    if isinstance(arg, (int, float)):
                        default = f" DEFAULT {arg}"
                    elif isinstance(arg, str):
                        default = f" DEFAULT '{arg}'"
                conn.execute(
                    text(
                        f"ALTER TABLE {table.name} "
                        f"ADD COLUMN {column.name} {sql_type}{default}"
                    )
                )
                added.append(f"{table.name}.{column.name}")

    if added:
        log.info("schema migration added columns: %s", ", ".join(added))
    return added
