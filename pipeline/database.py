"""SQLite schema: publications → first-pass relevance → second-pass statements → reviewed.

- `publication`: one row per article (`source` = "suspilne");
- `first_pass_annotation`: one row per publication and project (relevant yes/no);
- `second_pass_annotation`: one row per extracted statement, or one row with
  is_relevant=False when the second pass finds nothing;
- `reviewed`: the final dataset: the second pass checked row by row (statements corrected,
  split, added or removed), same columns. `second_pass_annotation` stays as the raw LLM output.
  The review was done by hand with model assistance, so no script writes this table; its
  content is exported to data/suspilne_annotations.xlsx (export_xlsx.py).

The database file comes from DATABASE_URL; the default is data/telegram.db in this repository.
The code never recreates or empties it: create_all() only adds tables that are missing, every
step appends. `--backup DIR` writes a consistent copy (SQLite backup API).
Step 3, create the tables: `uv run python pipeline/database.py`.
"""

import argparse
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    func,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

LOCAL_DB = Path(__file__).resolve().parents[1] / "data" / "telegram.db"
DEFAULT_DB = LOCAL_DB
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{DEFAULT_DB}")
PROJECT = "telegram"

# JSON columns keep Cyrillic readable ("телеграм", not "\\u0442…")
engine = create_engine(
    DATABASE_URL, json_serializer=lambda obj: json.dumps(obj, ensure_ascii=False)
)
Session = sessionmaker(bind=engine)


@event.listens_for(engine, "connect")
def _sqlite_pragmas(dbapi_connection: Any, _: Any) -> None:
    """SQLite ignores foreign keys unless asked; WAL lets readers work during a run."""
    if DATABASE_URL.startswith("sqlite"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


class Base(DeclarativeBase):
    pass


class Publication(Base):
    __tablename__ = "publication"
    __table_args__ = (UniqueConstraint("source", "external_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(Text, index=True)  # suspilne, hf, …
    external_id: Mapped[str] = mapped_column(Text)  # the source's own article ID
    url: Mapped[str | None] = mapped_column(Text)
    published: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    headline: Mapped[str | None] = mapped_column(Text)
    authors: Mapped[list[str] | None] = mapped_column(JSON)
    text: Mapped[str | None] = mapped_column(Text)
    language: Mapped[str | None] = mapped_column(Text)
    search_queries: Mapped[list[str] | None] = mapped_column(JSON)  # queries that found it
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    first_pass_annotations: Mapped[list["FirstPassAnnotation"]] = relationship(
        back_populates="publication", cascade="all, delete-orphan"
    )
    second_pass_annotations: Mapped[list["SecondPassAnnotation"]] = relationship(
        back_populates="publication", cascade="all, delete-orphan"
    )


class FirstPassAnnotation(Base):
    __tablename__ = "first_pass_annotation"
    __table_args__ = (UniqueConstraint("publication_id", "project"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    publication_id: Mapped[int] = mapped_column(
        ForeignKey("publication.id", ondelete="CASCADE"), index=True
    )
    project: Mapped[str] = mapped_column(Text)
    is_relevant: Mapped[bool]
    confidence: Mapped[int]
    evidence: Mapped[str | None] = mapped_column(Text)
    justification: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(Text)
    prompt_sha: Mapped[str] = mapped_column(Text)  # which prompt version produced it
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    publication: Mapped[Publication] = relationship(back_populates="first_pass_annotations")


class SecondPassAnnotation(Base):
    __tablename__ = "second_pass_annotation"
    # an article's statements are numbered 1..n (0 = the one is_relevant=False row), so the
    # same statement can never be stored twice
    __table_args__ = (UniqueConstraint("publication_id", "project", "statement_no"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    publication_id: Mapped[int] = mapped_column(
        ForeignKey("publication.id", ondelete="CASCADE"), index=True
    )
    project: Mapped[str] = mapped_column(Text)
    is_relevant: Mapped[bool]
    exclusion_justification: Mapped[str | None] = mapped_column(Text)
    statement_no: Mapped[int]  # 1..n; 0 for the is_relevant=False row
    # who
    speaker_name: Mapped[str | None] = mapped_column(Text)
    organisation: Mapped[str | None] = mapped_column(Text)
    actor_type: Mapped[str | None] = mapped_column(Text, index=True)
    # what, along the Cristiano & Monsees dimensions
    measure: Mapped[str | None] = mapped_column(Text, index=True)
    stance: Mapped[str | None] = mapped_column(Text)
    object: Mapped[str | None] = mapped_column(Text)  # conduct / control
    scope: Mapped[str | None] = mapped_column(Text)  # Telegram only / all platforms
    frame: Mapped[str | None] = mapped_column(Text)
    # evidence
    argument: Mapped[str | None] = mapped_column(Text)
    quote_uk: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[int | None]

    model: Mapped[str] = mapped_column(Text)
    prompt_sha: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    publication: Mapped[Publication] = relationship(back_populates="second_pass_annotations")


class Reviewed(Base):
    """The final dataset: second-pass statements after the manual review (same columns)."""

    __tablename__ = "reviewed"
    __table_args__ = (UniqueConstraint("publication_id", "project", "statement_no"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    publication_id: Mapped[int] = mapped_column(
        ForeignKey("publication.id", ondelete="CASCADE"), index=True
    )
    project: Mapped[str] = mapped_column(Text)
    is_relevant: Mapped[bool]
    exclusion_justification: Mapped[str | None] = mapped_column(Text)
    statement_no: Mapped[int]
    speaker_name: Mapped[str | None] = mapped_column(Text)
    organisation: Mapped[str | None] = mapped_column(Text)
    actor_type: Mapped[str | None] = mapped_column(Text, index=True)
    measure: Mapped[str | None] = mapped_column(Text, index=True)
    stance: Mapped[str | None] = mapped_column(Text)
    object: Mapped[str | None] = mapped_column(Text)
    scope: Mapped[str | None] = mapped_column(Text)
    frame: Mapped[str | None] = mapped_column(Text)
    argument: Mapped[str | None] = mapped_column(Text)
    quote_uk: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[int | None]
    model: Mapped[str] = mapped_column(Text)
    prompt_sha: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    publication: Mapped[Publication] = relationship()


def create_all() -> None:
    """Create the database file and any missing table; existing tables and rows are kept."""
    if DATABASE_URL.startswith("sqlite:///"):
        Path(DATABASE_URL.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(engine)  # CREATE TABLE only where missing; never drops


def backup(directory: Path) -> Path:
    """A consistent copy of the SQLite database as <directory>/telegram-<timestamp>.db."""
    source = DATABASE_URL.removeprefix("sqlite:///")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"telegram-{datetime.now():%Y%m%d-%H%M%S}.db"
    with sqlite3.connect(source) as src, sqlite3.connect(target) as dst:
        src.backup(dst)
    return target


def counts() -> dict[str, int]:
    """Rows per table."""
    with Session() as session:
        return {
            table.name: session.scalar(select(func.count()).select_from(table)) or 0
            for table in Base.metadata.sorted_tables
        }


def main(argv: list[str] | None = None) -> int:
    """Create missing tables, print row counts, optionally back up."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backup", type=Path, help="write a copy of the database to this folder")
    args = parser.parse_args(argv)
    create_all()
    print(f"{DATABASE_URL}: {counts()}")
    if args.backup:
        print(f"backup -> {backup(args.backup)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
