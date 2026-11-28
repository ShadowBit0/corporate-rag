import re
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit
from zipfile import BadZipFile

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import Engine, and_, exists, or_, select

from app.config import Settings
from app.db import documents, jobs, versions, write
from app.indexing import queue_version, save_original
from app.parsing import FORMATS, ParseError, validate_file

APP_ID = 0x52414741
FORMAT_VERSION = 1
MAX_REGULATIONS = 5_000
FIELDS = ("title", "department", "label", "origin_url", "filename", "checksum")
SCHEMA = """CREATE TABLE regulations (
    title TEXT NOT NULL, department TEXT NOT NULL, label TEXT NOT NULL,
    origin_url TEXT NOT NULL, filename TEXT NOT NULL, checksum TEXT NOT NULL,
    original BLOB NOT NULL
) STRICT"""


class ArchiveError(ValueError):
    pass


class Regulation(BaseModel):
    model_config = ConfigDict(strict=True)
    title: str = Field(min_length=1, max_length=250)
    department: str = Field(max_length=120)
    label: str = Field(max_length=100)
    origin_url: str = Field(max_length=1500)
    filename: str = Field(min_length=1, max_length=180)
    checksum: str = Field(pattern=r"^[a-f0-9]{64}$")

    @field_validator("filename")
    @classmethod
    def safe_filename(cls, value: str) -> str:
        if re.search(r"[/\\:\x00-\x1f]", value) or Path(value).suffix.lower() not in FORMATS:
            raise ValueError("Unsupported filename")
        return value

    @field_validator("origin_url")
    @classmethod
    def safe_url(cls, value: str) -> str:
        if value:
            link = urlsplit(value)
            if (
                link.scheme not in {"http", "https"}
                or not link.hostname
                or link.username is not None
            ):
                raise ValueError("Invalid URL")
        return value

    def identity(self) -> tuple[str, ...]:
        return (
            self.title,
            self.department,
            self.label,
            self.origin_url,
            Path(self.filename).suffix.lower(),
            self.checksum,
        )

    def source_key(self) -> tuple[str, ...]:
        return self.title.strip().casefold(), self.department.strip().casefold(), self.origin_url


def export_corpus(engine: Engine, settings: Settings, destination: Path) -> None:
    current = (
        select(versions)
        .join(documents, documents.c.active_version_id == versions.c.id)
        .where(documents.c.kind == "regulation", ~documents.c.deleted)
        .order_by(versions.c.title, versions.c.id)
    )
    with closing(sqlite3.connect(destination)) as archive, engine.connect() as connection:
        archive.execute(f"PRAGMA application_id = {APP_ID}")
        archive.execute(f"PRAGMA user_version = {FORMAT_VERSION}")
        archive.execute(SCHEMA)
        total = 0
        for count, row in enumerate(connection.execute(current).mappings(), 1):
            if count > MAX_REGULATIONS:
                raise ArchiveError("ARCHIVE_TOO_MANY_DOCUMENTS")
            original = settings.data_dir / "originals" / row.blob
            try:
                size = original.stat().st_size
                if not 0 < size <= settings.upload_limit:
                    raise ArchiveError("ARCHIVE_ORIGINAL_SIZE_LIMIT")
                total += size
                if total > settings.archive_limit:
                    raise ArchiveError("ARCHIVE_TOO_LARGE")
                data = original.read_bytes()
            except OSError as error:
                raise ArchiveError("ARCHIVE_ORIGINAL_UNAVAILABLE") from error
            if sha256(data).hexdigest() != row.checksum:
                raise ArchiveError("ARCHIVE_ORIGINAL_UNAVAILABLE")
            archive.execute(
                "INSERT INTO regulations VALUES (?, ?, ?, ?, ?, ?, ?)",
                (*[row[field] for field in FIELDS], data),
            )
        archive.commit()
    if destination.stat().st_size > settings.archive_limit:
        raise ArchiveError("ARCHIVE_TOO_LARGE")


def read_archive(path: Path, settings: Settings) -> list[tuple[Regulation, str]]:
    if path.stat().st_size > settings.archive_limit:
        raise ArchiveError("ARCHIVE_TOO_LARGE")
    prepared = []
    try:
        with closing(
            sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        ) as archive:
            archive.execute("PRAGMA trusted_schema = OFF")
            archive.execute("PRAGMA query_only = ON")
            deadline = monotonic() + 30
            archive.set_progress_handler(lambda: monotonic() > deadline, 10_000)
            tables = archive.execute("PRAGMA table_list").fetchall()
            if (
                archive.execute("PRAGMA application_id").fetchone()[0] != APP_ID
                or archive.execute("PRAGMA user_version").fetchone()[0] != FORMAT_VERSION
                or [row for row in tables if not row[1].startswith("sqlite_")]
                != [("main", "regulations", "table", 7, 0, 1)]
                or archive.execute(
                    "SELECT sql FROM sqlite_schema WHERE name='regulations'"
                ).fetchone()
                != (SCHEMA,)
            ):
                raise ArchiveError("INVALID_ARCHIVE_FORMAT")
            originals = archive.execute(
                "SELECT rowid, title, department, label, origin_url, filename, checksum, "
                "length(original) FROM regulations ORDER BY rowid"
            )
            entries = []
            for rowid, *metadata, size in originals:
                if len(entries) >= MAX_REGULATIONS:
                    raise ArchiveError("ARCHIVE_TOO_MANY_DOCUMENTS")
                if not 0 < size <= settings.upload_limit:
                    raise ArchiveError("INVALID_ARCHIVE_DOCUMENT")
                document = Regulation(**dict(zip(FIELDS, metadata, strict=True)))
                if not document.title.strip():
                    raise ArchiveError("INVALID_ARCHIVE_DOCUMENT")
                with archive.blobopen("regulations", "original", rowid, readonly=True) as original:
                    data = original.read()
                if sha256(data).hexdigest() != document.checksum:
                    raise ArchiveError("INVALID_ARCHIVE_CHECKSUM")
                validate_file(document.filename, data)
                entries.append((rowid, document))

            # Validate the entire archive before saving originals or queuing any jobs.
            for rowid, document in entries:
                with archive.blobopen("regulations", "original", rowid, readonly=True) as original:
                    blob = save_original(
                        settings, document.filename, original.read(), document.checksum
                    )
                prepared.append((document, blob))
    except ArchiveError:
        raise
    except (
        sqlite3.Error,
        TypeError,
        ValueError,
        ParseError,
        BadZipFile,
        Image.DecompressionBombError,
        OSError,
    ) as error:
        raise ArchiveError("INVALID_ARCHIVE_DOCUMENT") from error
    return prepared


def import_corpus(engine: Engine, settings: Settings, path: Path) -> dict:
    prepared = read_archive(path, settings)
    queued = 0
    conflicts = 0
    with write(engine) as connection:
        pending = exists(
            select(1).where(
                jobs.c.version_id == versions.c.id,
                jobs.c.status.in_(["queued", "running"]),
            )
        )
        existing = connection.execute(
            select(*(versions.c[field] for field in FIELDS))
            .join(documents, documents.c.id == versions.c.document_id)
            .where(
                and_(
                    documents.c.kind == "regulation",
                    ~documents.c.deleted,
                    or_(documents.c.active_version_id == versions.c.id, pending),
                )
            )
        ).mappings()
        active = [Regulation(**row) for row in existing]
        identities = {document.identity() for document in active}
        scopes = {document.source_key() for document in active}
        for document, blob in prepared:
            key = document.identity()
            if key in identities:
                continue
            if document.source_key() in scopes:
                conflicts += 1
                continue
            queue_version(connection, **document.model_dump(), blob=blob)
            identities.add(key)
            scopes.add(document.source_key())
            queued += 1
    return {"queued": queued, "skipped": len(prepared) - queued - conflicts, "conflicts": conflicts}
