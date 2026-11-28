import re
from asyncio import to_thread
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Annotated
from urllib.parse import urlsplit
from zipfile import BadZipFile

from fastapi import Depends, FastAPI, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from sqlalchemy import Engine, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import DBAPIError
from starlette.background import BackgroundTask

from app.agent import Agent, ConversationChanged, MessageInput
from app.config import Settings, get_settings
from app.corpus_archive import ArchiveError, export_corpus, import_corpus
from app.db import (
    chunks,
    documents,
    faq,
    jobs,
    make_engine,
    messages,
    outbox,
    sessions,
    tickets,
    users,
    versions,
    write,
)
from app.embedding import E5, EmbeddingError
from app.indexing import Indexer, revision
from app.llm import Llama
from app.parsing import ParseError
from app.retrieval import Retriever, Source, corpus_info, source_query

BATCH_FILES = 20


def fail(status: int, code: str) -> HTTPException:
    return HTTPException(status, code)


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    embedder: E5 | None = None,
    llama: Llama | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    engine = engine or make_engine(settings.database)
    embedder = embedder or E5(settings)
    llm = llama or Llama(settings)
    indexer = Indexer(engine, settings, embedder)
    agent = Agent(engine, settings, Retriever(engine, settings, embedder), llm)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if isinstance(llm, Llama):
                await llm.client.aclose()
            await to_thread(engine.dispose)

    api = FastAPI(
        title="Корпоративные регламенты",
        version="0.1.0",
        lifespan=lifespan,
        openapi_url="/api/openapi.json",
        docs_url=None,
        redoc_url=None,
    )

    @api.middleware("http")
    async def request_limits(request: Request, call_next):
        if request.url.path.startswith("/api/") and request.method in {"POST", "PUT", "PATCH"}:
            if request.headers.get("X-RAG-Request") != "1":
                return JSONResponse({"detail": "REQUEST_HEADER_REQUIRED"}, status_code=403)
            if request.headers.get("transfer-encoding"):
                return JSONResponse({"detail": "REQUEST_LENGTH_REQUIRED"}, status_code=411)
            try:
                size = int(request.headers.get("content-length", "0"))
            except ValueError:
                return JSONResponse({"detail": "INVALID_REQUEST_LENGTH"}, status_code=400)
            limits = {
                "/api/documents/upload": settings.upload_limit + 64 * 1024,
                "/api/documents/batch": max(settings.batch_upload_limit, settings.upload_limit)
                + 64 * 1024,
                "/api/corpus/archive": settings.archive_limit + 64 * 1024,
            }
            limit = limits.get(request.url.path, 16 * 1024)
            if size > limit:
                return JSONResponse({"detail": "REQUEST_TOO_LARGE"}, status_code=413)
        if request.url.path.startswith("/api/") and request.method == "DELETE":
            if request.headers.get("X-RAG-Request") != "1":
                return JSONResponse({"detail": "REQUEST_HEADER_REQUIRED"}, status_code=403)
        response = await call_next(request)
        if request.url.path == "/widget":
            ancestors = " ".join(settings.widget_origins) or "'none'"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; base-uri 'none'; object-src 'none'; form-action 'self'; "
                f"frame-ancestors {ancestors}"
            )
            response.headers["Cache-Control"] = "no-store"
            response.headers["Referrer-Policy"] = "no-referrer"
        else:
            previous = response.headers.get("Content-Security-Policy")
            response.headers["Content-Security-Policy"] = (
                f"{previous}; frame-ancestors 'none'" if previous else "frame-ancestors 'none'"
            )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @api.exception_handler(RequestValidationError)
    async def invalid_input(_request: Request, _error: RequestValidationError):
        return JSONResponse({"detail": "INVALID_INPUT"}, status_code=422)

    @api.exception_handler(DBAPIError)
    async def database_error(_request: Request, _error: DBAPIError):
        return JSONResponse({"detail": "DATABASE_UNAVAILABLE"}, status_code=503)

    def browser_session(request: Request) -> dict:
        browser = request.headers.get("X-RAG-Client", "")
        if not re.fullmatch("[a-f0-9]{64}", browser):
            raise fail(400, "BROWSER_SESSION_REQUIRED")
        identity = sha256(("lan-browser:" + browser).encode()).hexdigest()
        lookup = select(users.c.id).where(users.c.token_hash == identity)
        with engine.connect() as connection:
            user_id = connection.execute(lookup).scalar_one_or_none()
        if user_id is None:
            with write(engine) as connection:
                connection.execute(
                    insert(users)
                    .values(token_hash=identity, email=identity + "@browser.invalid")
                    .on_conflict_do_nothing(index_elements=[users.c.token_hash])
                )
                user_id = connection.execute(lookup).scalar_one()
        return {"id": user_id, "email": settings.lan_employee_email}

    User = Annotated[dict, Depends(browser_session)]

    @api.get(
        "/api/corpus/archive",
        response_class=FileResponse,
        responses={
            200: {
                "content": {
                    "application/vnd.sqlite3": {
                        "schema": {"type": "string", "format": "binary"},
                    }
                }
            }
        },
    )
    def download_archive() -> FileResponse:
        directory = TemporaryDirectory(dir=settings.data_dir)
        path = Path(directory.name) / "regulations.sqlite3"
        try:
            export_corpus(engine, settings, path)
        except ArchiveError as error:
            directory.cleanup()
            raise fail(413 if str(error) == "ARCHIVE_TOO_LARGE" else 409, str(error)) from error
        except (OSError, DBAPIError):
            directory.cleanup()
            raise
        return FileResponse(
            path,
            media_type="application/vnd.sqlite3",
            filename="regulations.sqlite3",
            background=BackgroundTask(directory.cleanup),
        )

    @api.post("/api/corpus/archive", status_code=202)
    def upload_archive(file: UploadFile) -> dict:
        if file.size is not None and file.size > settings.archive_limit:
            raise fail(413, "ARCHIVE_TOO_LARGE")
        try:
            with TemporaryDirectory(dir=settings.data_dir) as directory:
                path = Path(directory) / "import.sqlite3"
                with path.open("wb") as output:
                    copyfileobj(file.file, output, length=1024 * 1024)
                return import_corpus(engine, settings, path)
        except ArchiveError as error:
            raise fail(413 if str(error) == "ARCHIVE_TOO_LARGE" else 422, str(error)) from error

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @api.get("/ready")
    async def ready(response: Response) -> dict:
        def storage_status():
            with engine.connect() as connection:
                current = revision(connection)
                regulations, incomplete = corpus_info(connection)
            try:
                embedder.load()
                e5_ready = True
            except EmbeddingError:
                e5_ready = False
            return current, regulations, incomplete, e5_ready

        current, regulations, incomplete, e5_ready = await to_thread(storage_status)
        checks = {
            "embedding": e5_ready,
            "llm": await llm.ready(),
            "corpus": regulations > 0 and not incomplete,
            "smtp_configured": settings.smtp_ready,
            "imap_configured": settings.imap_ready,
        }
        model_ready = checks["llm"] or settings.llm_provider == "disabled"
        response.status_code = (
            200 if checks["embedding"] and checks["corpus"] and model_ready else 503
        )
        return {"checks": checks, "revision": current, "llm_provider": settings.llm_provider}

    @api.post("/api/chat/sessions", status_code=201)
    def new_session(user: User) -> dict:
        with write(engine) as connection:
            row = (
                connection.execute(
                    sessions.insert()
                    .values(user_id=user["id"])
                    .returning(sessions.c.id, sessions.c.created_at)
                )
                .mappings()
                .one()
            )
        return dict(row)

    @api.get("/api/chat/sessions")
    def list_sessions(user: User) -> list[dict]:
        with engine.connect() as connection:
            rows = connection.execute(
                select(
                    sessions.c.id,
                    sessions.c.created_at,
                    sessions.c.state,
                )
                .where(sessions.c.user_id == user["id"])
                .order_by(sessions.c.created_at.desc())
            ).all()
        return [
            {
                "id": row.id,
                "created_at": row.created_at,
                "title": row.state.get("question", "").split("\n", 1)[0][:90],
            }
            for row in rows
        ]

    @api.get("/api/chat/sessions/{session_id}/messages")
    def history(session_id: str, user: User) -> dict:
        with engine.connect() as connection:
            state = connection.execute(
                select(sessions.c.state).where(
                    sessions.c.id == session_id,
                    sessions.c.user_id == user["id"],
                )
            ).scalar_one_or_none()
            if state is None:
                raise fail(404, "SESSION_NOT_FOUND")
            rows = (
                connection.execute(
                    select(
                        messages.c.id,
                        messages.c.role,
                        messages.c.content,
                    )
                    .where(messages.c.session_id == session_id)
                    .order_by(messages.c.id)
                )
                .mappings()
                .all()
            )
            active_ids = {item["id"] for row in rows for item in row.content.get("sources", [])}
            if active_ids:
                active_ids = set(
                    connection.execute(
                        source_query.with_only_columns(chunks.c.id).where(
                            chunks.c.id.in_(active_ids)
                        )
                    ).scalars()
                )
        output = []
        for row in rows:
            content = dict(row.content)
            if "sources" in content:
                content["sources"] = [
                    item
                    if item["id"] in active_ids
                    else {
                        "id": item["id"],
                        "title": item["title"],
                        "inactive": True,
                    }
                    for item in content["sources"]
                ]
                if any(item.get("inactive") for item in content["sources"]):
                    content["notices"] = [
                        *content.get("notices", []),
                        "Часть источников в истории обновлена или отозвана.",
                    ]
            output.append({"id": row.id, "role": row.role, **content})
        return {"messages": output, "pending": state.get("pending")}

    @api.post("/api/chat/sessions/{session_id}/messages")
    async def chat(session_id: str, body: MessageInput, user: User) -> dict:
        try:
            return await agent.respond(session_id, user, body)
        except LookupError as error:
            raise fail(404, "SESSION_NOT_FOUND") from error
        except ConversationChanged as error:
            raise fail(409, "CONVERSATION_OR_INDEX_CHANGED") from error
        except ValueError as error:
            raise fail(422, str(error)) from error

    def upload_document(
        file: UploadFile,
        *,
        title: str = "",
        department: str = "",
        version: str = "",
        origin_url: str = "",
        document_id: str | None = None,
        created: str = "",
        modified: str = "",
        automatic: bool = False,
    ) -> dict:
        filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        if (
            not filename
            or len(filename) > 180
            or ":" in filename
            or any(ord(char) < 32 for char in filename)
        ):
            raise fail(422, "INVALID_FILENAME")
        data = file.file.read(settings.upload_limit + 1)
        if len(data) > settings.upload_limit:
            raise fail(413, "FILE_TOO_LARGE")
        try:
            link = urlsplit(origin_url) if origin_url else None
            if link and (
                link.scheme not in {"http", "https"} or not link.hostname or link.username
            ):
                raise ValueError
            title = title.strip() or (Path(filename).stem.strip() if automatic else "")
            if not title:
                raise ValueError
            key, job = indexer.stage(
                filename,
                data,
                title.strip(),
                department.strip(),
                version.strip(),
                origin_url,
                document_id,
                created=created,
                modified=modified,
                deduplicate=automatic,
            )
        except LookupError as error:
            raise fail(404, "DOCUMENT_NOT_FOUND") from error
        except (ValueError, OSError, BadZipFile, Image.DecompressionBombError) as error:
            code = str(error) if isinstance(error, ParseError) else "INVALID_DOCUMENT"
            raise fail(422, code) from error
        return {"id": key, "job_id": job}

    @api.post("/api/documents/upload", status_code=202)
    def upload(
        file: UploadFile,
        title: Annotated[str, Form(min_length=1, max_length=250)],
        department: Annotated[str, Form(max_length=120)] = "",
        version: Annotated[str, Form(max_length=100)] = "",
        origin_url: Annotated[str, Form(max_length=1500)] = "",
        document_id: Annotated[str | None, Form(max_length=32)] = None,
        created: Annotated[str, Form(max_length=32)] = "",
        modified: Annotated[str, Form(max_length=32)] = "",
    ) -> dict:
        return upload_document(
            file,
            title=title,
            department=department,
            version=version,
            origin_url=origin_url,
            document_id=document_id,
            created=created,
            modified=modified,
        )

    @api.post("/api/documents/batch", status_code=202)
    def upload_batch(
        files: list[UploadFile],
        created: Annotated[list[str] | None, Form()] = None,
        modified: Annotated[list[str] | None, Form()] = None,
    ) -> dict:
        if len(files) > BATCH_FILES:
            raise fail(422, "TOO_MANY_FILES")
        for dates in (created, modified):
            if dates and (len(dates) != len(files) or any(len(value) > 32 for value in dates)):
                raise fail(422, "INVALID_FILE_DATES")
        results = []
        for index, file in enumerate(files):
            try:
                result = upload_document(
                    file,
                    created=created[index] if created else "",
                    modified=modified[index] if modified else "",
                    automatic=True,
                )
            except HTTPException as error:
                result = {"error": error.detail}
            results.append({"filename": file.filename, **result})
        return {"files": results}

    @api.get("/api/documents/upload-policy")
    def upload_policy() -> dict:
        return {
            "files_per_request": BATCH_FILES,
            "file_bytes": settings.upload_limit,
            "batch_bytes": max(settings.batch_upload_limit, settings.upload_limit),
        }

    def document_list(document_id: str | None = None) -> list[dict]:
        latest = (
            select(jobs.c.id)
            .join(versions, versions.c.id == jobs.c.version_id)
            .where(versions.c.document_id == documents.c.id)
            .order_by(versions.c.created_at.desc(), jobs.c.created_at.desc())
            .limit(1)
            .correlate(documents)
            .scalar_subquery()
        )
        query = (
            select(
                documents.c.id,
                documents.c.title,
                documents.c.department,
                documents.c.active_version_id,
                jobs.c.status,
                versions.c.label.label("version"),
            )
            .select_from(
                documents.outerjoin(jobs, jobs.c.id == latest).outerjoin(
                    versions, versions.c.id == jobs.c.version_id
                )
            )
            .where(~documents.c.deleted, documents.c.kind == "regulation")
        )
        if document_id:
            query = query.where(documents.c.id == document_id)
        with engine.connect() as connection:
            return [
                dict(row)
                for row in connection.execute(query.order_by(documents.c.title)).mappings()
            ]

    @api.get("/api/documents")
    def list_documents() -> list[dict]:
        return document_list()

    @api.get("/api/documents/{document_id}")
    def get_document(document_id: str) -> dict:
        rows = document_list(document_id)
        if not rows:
            raise fail(404, "DOCUMENT_NOT_FOUND")
        return rows[0]

    @api.post("/api/documents/{document_id}/index", status_code=202)
    def reindex_document(document_id: str) -> dict:
        try:
            return {"job_id": indexer.reindex(document_id)}
        except LookupError as error:
            raise fail(404, "DOCUMENT_NOT_FOUND") from error

    @api.delete("/api/documents/{document_id}", status_code=204)
    def remove_document(document_id: str) -> Response:
        try:
            indexer.remove(document_id)
        except LookupError as error:
            raise fail(404, "DOCUMENT_NOT_FOUND") from error
        return Response(status_code=204)

    @api.get("/api/documents/{document_id}/versions")
    def list_versions(document_id: str) -> list[dict]:
        if not document_list(document_id):
            raise fail(404, "DOCUMENT_NOT_FOUND")
        with engine.connect() as connection:
            return [
                dict(row)
                for row in connection.execute(
                    select(
                        versions.c.id,
                        versions.c.filename,
                        versions.c.label,
                        versions.c.created_at,
                    )
                    .where(versions.c.document_id == document_id)
                    .order_by(versions.c.created_at.desc())
                ).mappings()
            ]

    @api.get("/api/documents/{document_id}/original")
    def original(document_id: str, version_id: str | None = None) -> FileResponse:
        with engine.connect() as connection:
            row = connection.execute(
                select(versions.c.blob, versions.c.filename)
                .join(
                    documents,
                    documents.c.active_version_id == versions.c.id,
                )
                .where(
                    documents.c.id == document_id,
                    ~documents.c.deleted,
                    documents.c.kind == "regulation",
                )
                .where(versions.c.id == version_id if version_id else True)
            ).one_or_none()
        if row is None or not row.blob:
            raise fail(404, "DOCUMENT_NOT_FOUND")
        path = settings.data_dir / "originals" / row.blob
        extension = path.suffix
        inline = {
            ".pdf": "application/pdf",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
        }
        if not path.is_file():
            raise fail(404, "FILE_NOT_FOUND")
        return FileResponse(
            path,
            filename=row.filename,
            media_type=inline.get(extension, "application/octet-stream"),
            content_disposition_type="inline" if extension in inline else "attachment",
            headers={"Content-Security-Policy": "sandbox", "X-Content-Type-Options": "nosniff"},
        )

    @api.get("/api/sources/{source_id}")
    def source(source_id: str) -> dict:
        with engine.connect() as connection:
            row = (
                connection.execute(
                    source_query.where(
                        chunks.c.id == source_id,
                        chunks.c.parent_id.is_not(None),
                    )
                )
                .mappings()
                .one_or_none()
            )
        if row is None:
            raise fail(404, "SOURCE_NOT_FOUND")
        return Source(**row).public()

    def job_data(job_id: str | None = None) -> list[dict]:
        query = select(
            jobs.c.id,
            versions.c.document_id,
            jobs.c.status,
            jobs.c.error,
            jobs.c.created_at,
        ).join(versions, versions.c.id == jobs.c.version_id)
        if job_id is not None:
            query = query.where(jobs.c.id == job_id)
        with engine.connect() as connection:
            return [
                dict(row)
                for row in connection.execute(
                    query.order_by(jobs.c.created_at.desc()).limit(100)
                ).mappings()
            ]

    @api.get("/api/indexing/jobs")
    def list_jobs() -> list[dict]:
        return job_data()

    @api.get("/api/indexing/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        rows = job_data(job_id)
        if not rows:
            raise fail(404, "JOB_NOT_FOUND")
        return rows[0]

    def ticket_data(user: dict, ticket_id: str | None = None) -> list[dict]:
        job = (
            select(jobs.c.status)
            .join(versions, versions.c.id == jobs.c.version_id)
            .where(versions.c.document_id == faq.c.document_id)
            .order_by(jobs.c.created_at.desc())
            .limit(1)
            .correlate(faq)
            .scalar_subquery()
        )
        query = (
            select(
                tickets.c.id,
                tickets.c.session_id,
                tickets.c.status,
                tickets.c.created_at,
                outbox.c.status.label("mail_status"),
                faq.c.id.label("faq_id"),
                faq.c.review_required,
                job.label("index_status"),
            )
            .join(outbox)
            .outerjoin(faq, faq.c.ticket_id == tickets.c.id)
        )
        query = query.where(tickets.c.user_id == user["id"])
        if ticket_id:
            query = query.where(tickets.c.id == ticket_id)
        with engine.connect() as connection:
            rows = connection.execute(query.order_by(tickets.c.created_at.desc())).mappings().all()
        return [
            {
                **dict(row),
                "status": "review_required"
                if row.review_required
                else ("index_failed" if row.index_status == "failed" else row.status),
                "mail_status": "unconfigured"
                if row.mail_status == "queued" and not settings.smtp_ready
                else row.mail_status,
                "faq_id": row.faq_id
                if row.status == "resolved" and not row.review_required
                else None,
            }
            for row in rows
        ]

    @api.get("/api/tickets")
    def list_tickets(user: User) -> list[dict]:
        return ticket_data(user)

    @api.get("/api/tickets/{ticket_id}")
    def get_ticket(ticket_id: str, user: User) -> dict:
        rows = ticket_data(user, ticket_id)
        if not rows:
            raise fail(404, "TICKET_NOT_FOUND")
        return rows[0]

    def faq_data(entry_id: str | None = None) -> list[dict]:
        query = (
            select(faq.c.id, faq.c.question, faq.c.answer, faq.c.context)
            .join(
                documents,
                documents.c.id == faq.c.document_id,
            )
            .where(
                ~faq.c.review_required,
                ~documents.c.deleted,
                documents.c.active_version_id.is_not(None),
            )
        )
        if entry_id:
            query = query.where(faq.c.id == entry_id)
        with engine.connect() as connection:
            rows = connection.execute(query.order_by(faq.c.created_at.desc())).mappings().all()
        return [
            {
                **dict(row),
                "context": {
                    key: value
                    for key, value in row.context.items()
                    if key in {"departments", "has_contract"}
                },
            }
            for row in rows
        ]

    @api.get("/api/knowledge/faq")
    def list_faq() -> list[dict]:
        return faq_data()

    @api.get("/api/knowledge/faq/{entry_id}")
    def get_faq(entry_id: str) -> dict:
        rows = faq_data(entry_id)
        if not rows:
            raise fail(404, "FAQ_NOT_FOUND")
        return rows[0]

    front = Path(__file__).with_name("static")

    @api.get("/widget", include_in_schema=False)
    def widget() -> FileResponse:
        return FileResponse(front / "index.html", media_type="text/html")

    api.mount("/", StaticFiles(directory=front, html=True), name="frontend")
    return api
