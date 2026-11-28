from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import time
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    event,
)
from sqlalchemy.engine import URL, Connection, Engine

metadata = MetaData()


def uid() -> str:
    return uuid4().hex


def id_column() -> Column:
    return Column("id", Text, primary_key=True, default=uid)


def created_column() -> Column:
    return Column("created_at", Float, nullable=False, default=time)


users = Table(
    "users",
    metadata,
    id_column(),
    Column("email", Text, nullable=False, unique=True),
    Column("token_hash", Text, nullable=False, unique=True),
    Column("admin", Boolean, nullable=False, default=False),
)
sessions = Table(
    "sessions",
    metadata,
    id_column(),
    Column("user_id", ForeignKey("users.id"), nullable=False, index=True),
    Column("state", JSON, nullable=False, default=dict),
    Column("revision", Integer, nullable=False, default=0),
    created_column(),
)
messages = Table(
    "messages",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("session_id", ForeignKey("sessions.id"), nullable=False, index=True),
    Column("role", Text, nullable=False),
    Column("content", JSON, nullable=False),
    created_column(),
)
documents = Table(
    "documents",
    metadata,
    id_column(),
    Column("title", Text, nullable=False),
    Column("department", Text, nullable=False, default=""),
    Column("origin_url", Text, nullable=False, default=""),
    Column("kind", Text, nullable=False, default="regulation"),
    Column("active_version_id", ForeignKey("document_versions.id"), nullable=True),
    Column("deleted", Boolean, nullable=False, default=False),
    created_column(),
)
versions = Table(
    "document_versions",
    metadata,
    id_column(),
    Column("document_id", ForeignKey("documents.id"), nullable=False, index=True),
    Column("filename", Text, nullable=False),
    Column("blob", Text, nullable=False),
    Column("checksum", Text, nullable=False),
    Column("label", Text, nullable=False, default=""),
    Column("title", Text, nullable=False),
    Column("department", Text, nullable=False, default=""),
    Column("origin_url", Text, nullable=False, default=""),
    created_column(),
)
jobs = Table(
    "indexing_jobs",
    metadata,
    id_column(),
    Column("version_id", ForeignKey("document_versions.id"), nullable=False, index=True),
    Column("status", Text, nullable=False, default="queued"),
    Column("error", Text),
    Column("lease_until", Float),
    Column("lease_token", Text),
    created_column(),
)
chunks = Table(
    "chunks",
    metadata,
    id_column(),
    Column("version_id", ForeignKey("document_versions.id"), nullable=False, index=True),
    Column("parent_id", ForeignKey("chunks.id"), index=True),
    Column("position", Integer, nullable=False),
    Column("text", Text, nullable=False),
    Column("location", JSON, nullable=False),
    Column("embedding", LargeBinary),
    Column("embedding_space", Text),
)
index_state = Table(
    "index_revision",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("revision", Integer, nullable=False),
)
tickets = Table(
    "tickets",
    metadata,
    id_column(),
    Column("session_id", ForeignKey("sessions.id"), nullable=False, index=True),
    Column("user_id", ForeignKey("users.id"), nullable=False, index=True),
    Column("situation_id", Text, nullable=False),
    Column("question", Text, nullable=False),
    Column("context", JSON, nullable=False),
    Column("source_versions", JSON, nullable=False),
    Column("index_revision", Integer, nullable=False),
    Column("status", Text, nullable=False, default="queued"),
    UniqueConstraint("session_id", "situation_id"),
    created_column(),
)
outbox = Table(
    "email_outbox",
    metadata,
    id_column(),
    Column("ticket_id", ForeignKey("tickets.id"), nullable=False, unique=True),
    Column("message_id", Text, nullable=False, unique=True),
    Column("sender", Text, nullable=False),
    Column("recipient", Text, nullable=False),
    Column("cc", Text, nullable=False),
    Column("status", Text, nullable=False, default="queued"),
    Column("attempts", Integer, nullable=False, default=0),
    Column("next_at", Float, nullable=False, default=time),
    Column("error", Text),
)
incoming = Table(
    "email_messages",
    metadata,
    id_column(),
    Column("ticket_id", ForeignKey("tickets.id"), nullable=False),
    Column("message_id", Text, nullable=False, unique=True),
    Column("sender", Text, nullable=False),
    Column("raw", LargeBinary, nullable=False),
    created_column(),
)
faq = Table(
    "faq",
    metadata,
    id_column(),
    Column("ticket_id", ForeignKey("tickets.id"), nullable=False, unique=True),
    Column("message_id", ForeignKey("email_messages.id"), nullable=False),
    Column("document_id", ForeignKey("documents.id"), nullable=False, unique=True),
    Column("question", Text, nullable=False),
    Column("answer", Text, nullable=False),
    Column("context", JSON, nullable=False),
    Column("review_required", Boolean, nullable=False, default=False),
    created_column(),
)
faq_versions = Table(
    "faq_documents",
    metadata,
    Column("faq_id", ForeignKey("faq.id"), primary_key=True),
    Column("version_id", ForeignKey("document_versions.id"), primary_key=True),
)

Index("ix_jobs_status_created", jobs.c.status, jobs.c.created_at)
Index("ix_outbox_status_next", outbox.c.status, outbox.c.next_at)


def make_engine(path: Path) -> Engine:
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite", database=str(path)), connect_args={"timeout": 5})

    @event.listens_for(engine, "connect")
    def configure(connection, _record) -> None:
        connection.isolation_level = None
        cursor = connection.cursor()
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()

    @event.listens_for(engine, "begin")
    def begin(connection: Connection) -> None:
        mode = "BEGIN IMMEDIATE" if connection.get_execution_options().get("write") else "BEGIN"
        connection.exec_driver_sql(mode)

    return engine


@contextmanager
def write(engine: Engine) -> Iterator[Connection]:
    with engine.connect().execution_options(write=True) as connection, connection.begin():
        yield connection
