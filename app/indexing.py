import json
import re
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import time

import numpy as np
from pymorphy3 import MorphAnalyzer
from sqlalchemy import Connection, Engine, exists, or_, select

from app.config import Settings
from app.db import (
    chunks,
    documents,
    faq,
    faq_versions,
    index_state,
    jobs,
    tickets,
    uid,
    versions,
    write,
)
from app.embedding import E5
from app.parsing import Block, ParseError, Parser, detect_version, validate_file

TOKEN = re.compile(r"[^\W_]+(?:[.-][^\W_]+)*", re.UNICODE)
RUSSIAN = re.compile(r"[а-яё]{3,}", re.I)


@lru_cache
def morphology() -> MorphAnalyzer:
    return MorphAnalyzer()


@lru_cache(maxsize=20000)
def lemma(word: str) -> str:
    if RUSSIAN.fullmatch(word) and not word.isupper():
        return morphology().parse(word.lower())[0].normal_form
    return word.lower()


def lexical_terms(text: str) -> list[str]:
    return TOKEN.findall(text)


def normalized_terms(text: str) -> str:
    return " ".join(lemma(term) for term in lexical_terms(text))


def revision(connection: Connection) -> int:
    return connection.execute(select(index_state.c.revision)).scalar_one()


def bump_revision(connection: Connection) -> None:
    connection.execute(index_state.update().values(revision=index_state.c.revision + 1))


def split_blocks(blocks: list[Block], embedder: E5, settings: Settings) -> list[Block]:
    pieces = []
    for block in blocks:
        offsets = [(start, end) for start, end in embedder.offsets(block.text) if end > start]
        if len(offsets) <= settings.child_tokens:
            pieces.append(block)
            continue
        step = settings.child_tokens - settings.overlap_tokens
        for start in range(0, len(offsets), step):
            stop = min(start + settings.child_tokens, len(offsets))
            text = block.text[offsets[start][0] : offsets[stop - 1][1]]
            pieces.append(replace(block, text=text, reliable=False))
            if stop == len(offsets):
                break
    return pieces


def make_chunks(
    version_id: str,
    title: str,
    department: str,
    blocks: list[Block],
    embedder: E5,
    settings: Settings,
    *,
    faq_question: str = "",
) -> tuple[list[dict], list[dict]]:
    parents: list[dict] = []
    children: list[dict] = []
    passages = []
    group: list[Block] = []
    parent_id = sha256(f"{version_id}:parent:0".encode()).hexdigest()[:32]
    size = 0

    def finish_parent() -> None:
        if group:
            location = asdict(group[0])
            del location["text"]
            parents.append(
                dict(
                    id=parent_id,
                    version_id=version_id,
                    position=len(parents),
                    text="\n\n".join(block.text for block in group),
                    location=location,
                )
            )

    for block in split_blocks(blocks, embedder, settings):
        amount = embedder.count(block.text)
        if group and (
            size + amount + 2 > settings.parent_tokens
            or (block.section, block.page) != (group[0].section, group[0].page)
        ):
            finish_parent()
            group, size = [], 0
            parent_id = sha256(f"{version_id}:parent:{len(parents)}".encode()).hexdigest()[:32]
        group.append(block)
        size += amount + 2
        location = asdict(block)
        del location["text"]
        position = len(children)
        identity = json.dumps([version_id, position, block.text, location], sort_keys=True)
        children.append(
            dict(
                id=sha256(identity.encode()).hexdigest()[:32],
                version_id=version_id,
                parent_id=parent_id,
                position=position,
                text=block.text,
                location=location,
            )
        )
        header = "\n".join(
            value
            for value in (title, department, block.section, block.clause, faq_question)
            if value
        )
        offset = embedder.offsets(header)
        if len(offset) > 90:
            header = header[: offset[89][1]]
        passages.append(f"{header}\n{block.text}")
    finish_parent()
    if not children:
        raise ParseError("NO_INDEXABLE_TEXT")
    for child, passage, vector in zip(children, passages, embedder.encode(passages), strict=True):
        child["embedding"] = vector.astype(np.dtype("<f4"), copy=False).tobytes()
        child["embedding_space"] = embedder.space
        child["lexical"] = passage
    return parents, children


def deactivate_versions(connection: Connection, version_ids: list[str]) -> None:
    if not version_ids:
        return
    connection.exec_driver_sql(
        f"DELETE FROM chunks_fts WHERE chunk_id IN ("
        f"SELECT id FROM chunks WHERE version_id IN ({','.join('?' for _ in version_ids)}))",
        tuple(version_ids),
    )


def review_faq(connection: Connection, old_version: str | None) -> None:
    linked = select(faq_versions.c.faq_id).where(faq_versions.c.version_id == old_version)
    unlinked = ~exists(select(1).where(faq_versions.c.faq_id == faq.c.id))
    affected = connection.execute(
        select(faq.c.id, documents.c.active_version_id)
        .join(documents, documents.c.id == faq.c.document_id)
        .where(~faq.c.review_required, or_(faq.c.id.in_(linked), unlinked))
    ).all()
    if affected:
        connection.execute(
            faq.update()
            .where(faq.c.id.in_([row.id for row in affected]))
            .values(review_required=True)
        )
        deactivate_versions(
            connection, [row.active_version_id for row in affected if row.active_version_id]
        )


def save_original(settings: Settings, filename: str, data: bytes, digest: str) -> str:
    blob = f"{digest}{Path(filename).suffix.lower()}"
    folder = settings.data_dir / "originals"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / blob
    if not target.is_file():
        temporary = folder / f".{uid()}.upload"
        try:
            temporary.write_bytes(data)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return blob


def queue_version(
    connection: Connection,
    *,
    filename: str,
    blob: str,
    checksum: str,
    title: str,
    department: str,
    label: str,
    origin_url: str,
    document_id: str | None = None,
) -> tuple[str, str]:
    if document_id is None:
        document_id = uid()
        connection.execute(
            documents.insert().values(
                id=document_id,
                title=title,
                department=department,
                origin_url=origin_url,
            )
        )
    version_id, job_id = uid(), uid()
    connection.execute(
        versions.insert().values(
            id=version_id,
            document_id=document_id,
            filename=filename,
            blob=blob,
            checksum=checksum,
            title=title,
            department=department,
            label=label,
            origin_url=origin_url,
        )
    )
    connection.execute(jobs.insert().values(id=job_id, version_id=version_id))
    return document_id, job_id


class Indexer:
    def __init__(self, engine: Engine, settings: Settings, embedder: E5):
        self.engine = engine
        self.settings = settings
        self.embedder = embedder
        self.parser = Parser(settings)

    def stage(
        self,
        filename: str,
        data: bytes,
        title: str,
        department: str,
        label: str,
        origin_url: str,
        document_id: str | None,
        *,
        created: str = "",
        modified: str = "",
        deduplicate: bool = False,
    ) -> tuple[str, str]:
        validate_file(filename, data)
        label = label or detect_version(filename, data, created=created, modified=modified)
        digest = sha256(data).hexdigest()
        blob = save_original(self.settings, filename, data, digest)
        with write(self.engine) as connection:
            if document_id:
                active = (
                    connection.execute(
                        select(documents).where(
                            documents.c.id == document_id,
                            ~documents.c.deleted,
                            documents.c.kind == "regulation",
                        )
                    )
                    .mappings()
                    .one_or_none()
                )
                if active is None:
                    raise LookupError("DOCUMENT_NOT_FOUND")
                latest = (
                    connection.execute(
                        select(versions, jobs.c.id.label("job_id"), jobs.c.status)
                        .join(jobs, jobs.c.version_id == versions.c.id)
                        .where(versions.c.document_id == document_id)
                        .order_by(versions.c.created_at.desc(), jobs.c.created_at.desc())
                        .limit(1)
                    )
                    .mappings()
                    .one_or_none()
                )
                if (
                    latest
                    and str(latest.status) in {"queued", "running", "indexed"}
                    and (
                        latest.checksum,
                        latest.title,
                        latest.department,
                        latest.label,
                        latest.origin_url,
                    )
                    == (digest, title, department, label, origin_url)
                ):
                    return document_id, latest.job_id
            elif deduplicate:
                matching = connection.execute(
                    select(documents.c.id, jobs.c.id)
                    .join(versions, versions.c.document_id == documents.c.id)
                    .join(jobs, jobs.c.version_id == versions.c.id)
                    .where(
                        ~documents.c.deleted,
                        documents.c.kind == "regulation",
                        versions.c.filename == filename,
                        versions.c.checksum == digest,
                        versions.c.title == title,
                        versions.c.department == department,
                        versions.c.label == label,
                        versions.c.origin_url == origin_url,
                        or_(
                            documents.c.active_version_id == versions.c.id,
                            jobs.c.status.in_(["queued", "running"]),
                        ),
                    )
                    .limit(1)
                ).first()
                if matching:
                    return matching[0], matching[1]
            return queue_version(
                connection,
                filename=filename,
                blob=blob,
                checksum=digest,
                title=title,
                department=department,
                label=label,
                origin_url=origin_url,
                document_id=document_id,
            )

    def reindex(self, document_id: str) -> str:
        with write(self.engine) as connection:
            row = connection.execute(
                select(versions.c.id)
                .join(documents, documents.c.id == versions.c.document_id)
                .where(
                    documents.c.id == document_id,
                    ~documents.c.deleted,
                    documents.c.kind == "regulation",
                )
                .order_by(versions.c.created_at.desc())
                .limit(1)
            ).first()
            if row is None:
                raise LookupError("DOCUMENT_NOT_FOUND")
            job_id = connection.execute(
                select(jobs.c.id).where(
                    jobs.c.version_id == row.id, jobs.c.status.in_(["queued", "running"])
                )
            ).scalar()
            if job_id:
                return job_id
            return connection.execute(
                jobs.insert().values(version_id=row.id).returning(jobs.c.id)
            ).scalar_one()

    def remove(self, document_id: str) -> None:
        with write(self.engine) as connection:
            row = (
                connection.execute(
                    select(documents).where(
                        documents.c.id == document_id,
                        ~documents.c.deleted,
                        documents.c.kind == "regulation",
                    )
                )
                .mappings()
                .one_or_none()
            )
            if row is None:
                raise LookupError("DOCUMENT_NOT_FOUND")
            connection.execute(
                documents.update().where(documents.c.id == row.id).values(deleted=True)
            )
            connection.execute(
                jobs.update()
                .where(
                    jobs.c.version_id.in_(
                        select(versions.c.id).where(versions.c.document_id == row.id)
                    ),
                    jobs.c.status.in_(["queued", "running"]),
                )
                .values(status="superseded", lease_token=None, lease_until=None)
            )
            if row.active_version_id:
                deactivate_versions(connection, [row.active_version_id])
                review_faq(connection, row.active_version_id)
            bump_revision(connection)

    def run_one(self) -> bool:
        with write(self.engine) as connection:
            now = time()
            job = (
                connection.execute(
                    select(jobs)
                    .where(
                        or_(
                            jobs.c.status == "queued",
                            (jobs.c.status == "running") & (jobs.c.lease_until < now),
                        )
                    )
                    .order_by(jobs.c.created_at)
                    .limit(1)
                )
                .mappings()
                .one_or_none()
            )
            if job is None:
                return False
            token = uid()
            connection.execute(
                jobs.update()
                .where(jobs.c.id == job.id)
                .values(
                    status="running",
                    lease_until=now + max(900, self.settings.parse_timeout * 3),
                    lease_token=token,
                    error=None,
                )
            )
        try:
            self._index(job.id, job.version_id, token)
        except Exception as error:
            code = error.args[0] if isinstance(error, ParseError) else type(error).__name__
            with write(self.engine) as connection:
                connection.execute(
                    jobs.update()
                    .where(
                        jobs.c.id == job.id,
                        jobs.c.lease_token == token,
                    )
                    .values(status="failed", error=code, lease_until=None, lease_token=None)
                )
        return True

    def _index(self, job_id: str, version_id: str, lease: str) -> None:
        with self.engine.connect() as connection:
            version = (
                connection.execute(
                    select(versions).where(
                        versions.c.id == version_id,
                    )
                )
                .mappings()
                .one()
            )
            entry = (
                connection.execute(
                    select(faq).where(
                        faq.c.document_id == version.document_id,
                    )
                )
                .mappings()
                .one_or_none()
            )
        if entry:
            blocks = [Block(entry.answer, method="expert")]
        else:
            raw = (self.settings.data_dir / "originals" / version.blob).read_bytes()
            if sha256(raw).hexdigest() != version.checksum:
                raise ParseError("FILE_CHECKSUM_MISMATCH")
            blocks = self.parser.parse(version.filename, raw)
        parents, children = make_chunks(
            version.id,
            version.title,
            version.department,
            blocks,
            self.embedder,
            self.settings,
            faq_question=entry.question if entry else "",
        )
        lexical = []
        for chunk in children:
            passage = chunk.pop("lexical")
            lexical.append((chunk["id"], passage, normalized_terms(passage)))
        with write(self.engine) as connection:
            lease_filter = (jobs.c.id == job_id) & (jobs.c.lease_token == lease)
            if not connection.execute(select(jobs.c.id).where(lease_filter)).scalar():
                return
            doc = (
                connection.execute(
                    select(documents).where(
                        documents.c.id == version.document_id,
                    )
                )
                .mappings()
                .one()
            )
            latest = connection.execute(
                select(versions.c.id)
                .where(
                    versions.c.document_id == doc.id,
                )
                .order_by(versions.c.created_at.desc())
                .limit(1)
            ).scalar_one()
            withdrawn = (
                entry
                and connection.execute(
                    select(faq.c.review_required).where(
                        faq.c.id == entry.id,
                    )
                ).scalar_one()
            )
            final_status = "superseded"
            if not doc.deleted and latest == version.id and not withdrawn:
                deactivate_versions(connection, list({version.id, doc.active_version_id} - {None}))
                connection.execute(
                    chunks.delete().where(
                        chunks.c.version_id == version.id,
                        chunks.c.parent_id.is_not(None),
                    )
                )
                connection.execute(chunks.delete().where(chunks.c.version_id == version.id))
                connection.execute(chunks.insert(), parents)
                connection.execute(chunks.insert(), children)
                connection.exec_driver_sql(
                    "INSERT INTO chunks_fts(chunk_id, original, normalized) VALUES (?, ?, ?)",
                    lexical,
                )
                connection.execute(
                    documents.update()
                    .where(documents.c.id == doc.id)
                    .values(
                        active_version_id=version.id,
                        title=version.title,
                        department=version.department,
                        origin_url=version.origin_url,
                    )
                )
                if entry:
                    connection.execute(
                        tickets.update()
                        .where(tickets.c.id == entry.ticket_id)
                        .values(status="resolved")
                    )
                elif doc.active_version_id != version.id:
                    review_faq(connection, doc.active_version_id)
                bump_revision(connection)
                final_status = "indexed"
            connection.execute(
                jobs.update()
                .where(lease_filter)
                .values(
                    status=final_status,
                    lease_until=None,
                    lease_token=None,
                )
            )
