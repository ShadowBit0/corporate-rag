from dataclasses import dataclass
from threading import Lock

import numpy as np
from numpy.typing import NDArray
from sqlalchemy import Connection, Engine, or_, select

from app.config import Settings
from app.db import chunks, documents, faq, jobs, versions
from app.embedding import DIMENSION, E5, EmbeddingError
from app.indexing import lemma, lexical_terms, revision

STOP_TERMS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "should",
    "the",
    "to",
    "we",
    "what",
    "when",
    "where",
    "who",
    "with",
    "you",
    "а",
    "в",
    "во",
    "где",
    "для",
    "до",
    "и",
    "из",
    "или",
    "как",
    "когда",
    "кто",
    "ли",
    "на",
    "о",
    "об",
    "от",
    "по",
    "при",
    "с",
    "со",
    "у",
    "что",
}

source_query = (
    select(
        chunks.c.id,
        chunks.c.parent_id,
        chunks.c.position,
        chunks.c.text,
        chunks.c.location,
        chunks.c.version_id,
        documents.c.title,
        documents.c.department,
        documents.c.kind,
        documents.c.id.label("document_id"),
        documents.c.origin_url,
        versions.c.label,
        faq.c.context.label("faq_context"),
    )
    .join(versions, versions.c.id == chunks.c.version_id)
    .join(documents, documents.c.active_version_id == versions.c.id)
    .outerjoin(faq, faq.c.document_id == documents.c.id)
    .where(~documents.c.deleted, or_(faq.c.id.is_(None), ~faq.c.review_required))
)


@dataclass(frozen=True)
class Source:
    id: str
    parent_id: str
    position: int
    text: str
    location: dict
    version_id: str
    title: str
    department: str
    kind: str
    document_id: str
    origin_url: str
    label: str
    faq_context: dict | None

    def public(self, *, include_text: bool = True) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "department": self.department,
            "kind": self.kind,
            "version": self.label,
            **self.location,
            "url": f"/api/sources/{self.id}",
            "document_url": f"/api/documents/{self.document_id}/original?version_id={self.version_id}"
            if self.kind == "regulation"
            else None,
            "origin_url": self.origin_url or None,
            **({"text": self.text} if include_text else {}),
        }


@dataclass(frozen=True)
class Snapshot:
    revision: int
    sources: list[Source]
    vectors: NDArray[np.float32]
    space: str


@dataclass(frozen=True)
class Result:
    revision: int
    sources: list[Source]
    departments: list[str]
    incomplete: bool
    regulations: int


def corpus_info(connection: Connection) -> tuple[int, bool]:
    draft = (
        select(jobs.c.status)
        .join(versions, versions.c.id == jobs.c.version_id)
        .where(versions.c.document_id == documents.c.id)
        .order_by(versions.c.created_at.desc(), jobs.c.created_at.desc())
        .limit(1)
        .correlate(documents)
        .scalar_subquery()
    )
    rows = connection.execute(
        select(documents.c.active_version_id, draft.label("status")).where(
            documents.c.kind == "regulation", ~documents.c.deleted
        )
    ).all()
    return sum(row.active_version_id is not None for row in rows), any(
        row.status != "indexed" for row in rows
    )


def applicable(source: Source, context: dict) -> bool:
    departments = context.get("departments", [])
    if departments and source.department and source.department not in departments:
        return False
    if source.faq_context is None:
        return True
    if source.faq_context.get("department_unknown"):
        return False
    if sorted(source.faq_context.get("departments", [])) != sorted(departments):
        return False
    return all(
        context.get(key) == value
        for key, value in source.faq_context.items()
        if key not in {"departments", "department_unknown"}
    )


def fts_expression(query: str) -> str:
    words = [
        term for term in lexical_terms(query) if term.isupper() or term.casefold() not in STOP_TERMS
    ][:100]
    return " OR ".join(
        f'"{term}"'
        for term in dict.fromkeys(word.casefold() for word in [*words, *map(lemma, words)])
    )


class Retriever:
    def __init__(self, engine: Engine, settings: Settings, embedder: E5):
        self.engine = engine
        self.settings = settings
        self.embedder = embedder
        self._lock = Lock()
        self._cache: Snapshot | None = None

    def _snapshot(self, connection: Connection, current: int) -> Snapshot:
        with self._lock:
            if self._cache and self._cache.revision == current:
                return self._cache
            rows = connection.execute(
                source_query.add_columns(chunks.c.embedding, chunks.c.embedding_space)
                .where(chunks.c.parent_id.is_not(None))
                .order_by(chunks.c.id)
            ).mappings()
            sources, vectors, spaces = [], [], set()
            for row in rows:
                payload = dict(row)
                raw = payload.pop("embedding")
                spaces.add(payload.pop("embedding_space"))
                if raw is None or len(raw) != 4 * DIMENSION:
                    raise EmbeddingError("INDEX_INVALID_VECTOR")
                sources.append(Source(**payload))
                vectors.append(np.frombuffer(raw, dtype="<f4"))
            if len(spaces) > 1:
                raise EmbeddingError("INDEX_REQUIRES_REBUILD")
            matrix = np.stack(vectors) if vectors else np.empty((0, DIMENSION), dtype=np.float32)
            if not np.isfinite(matrix).all():
                raise EmbeddingError("INDEX_INVALID_VECTOR")
            snapshot = Snapshot(current, sources, matrix, next(iter(spaces), ""))
            if self._cache is None or current >= self._cache.revision:
                self._cache = snapshot
            return snapshot

    def search(self, question: str, context: dict) -> Result:
        query = "\n".join(
            [
                question,
                *context.get("departments", []),
                *(
                    f"{key}: {value}"
                    for key, value in context.items()
                    if key not in {"departments", "department_unknown"}
                ),
            ]
        )
        with self.engine.connect() as connection:
            current = revision(connection)
            regulations, incomplete = corpus_info(connection)
            snapshot = self._snapshot(connection, current)
            candidates = [
                index
                for index, source in enumerate(snapshot.sources)
                if applicable(source, context)
            ]
            departments = sorted(
                {
                    source.department
                    for source in snapshot.sources
                    if source.department and source.kind == "regulation"
                }
            )
            sparse = []
            fts = fts_expression(query)
            if candidates and fts:
                sparse = list(
                    connection.exec_driver_sql(
                        "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? "
                        "ORDER BY bm25(chunks_fts, 0, 1, 0.7), chunk_id",
                        (fts,),
                    ).scalars()
                )
        if not candidates:
            return Result(current, [], departments, incomplete, regulations)
        if snapshot.space != self.embedder.space:
            raise EmbeddingError("INDEX_REQUIRES_REBUILD")
        offsets = self.embedder.offsets(query)
        if len(offsets) > 500:
            query = query[: offsets[499][1]]
        dense_scores = snapshot.vectors @ self.embedder.encode([query], query=True)[0]
        dense_ranks = sorted(candidates, key=lambda index: -dense_scores[index])
        by_id = {snapshot.sources[index].id: index for index in candidates}
        sparse_ranks = [by_id[key] for key in sparse if key in by_id]

        def fuse(department: str | None = None) -> list[int]:
            scores: dict[int, float] = {}
            for ranked, top in (
                (dense_ranks, self.settings.dense_top),
                (sparse_ranks, self.settings.sparse_top),
            ):
                eligible = [
                    index
                    for index in ranked
                    if department is None or snapshot.sources[index].department == department
                ]
                for rank, index in enumerate(eligible[:top], 1):
                    scores[index] = scores.get(index, 0.0) + 1 / (rank + self.settings.rrf_k)
            return sorted(scores, key=lambda index: (-scores[index], index))

        requested = context.get("departments", [])
        coverage = requested if requested else departments[:6]
        ranked = fuse()
        kept = []
        if len(coverage) > 1:
            for department in coverage:
                kept.extend(fuse(department)[:1])
        primary = ranked[:1] if len(requested) <= 1 else []
        kept = list(dict.fromkeys([*primary, *kept, *ranked]))[
            : max(len(kept) + len(primary), self.settings.final_top)
        ]
        roots = [snapshot.sources[index] for index in kept]
        expanded = list(roots)
        seen = {source.id for source in roots}
        for source in roots:
            if source.kind == "expert":
                continue
            siblings = sorted(
                (
                    snapshot.sources[index]
                    for index in candidates
                    if snapshot.sources[index].parent_id == source.parent_id
                    and snapshot.sources[index].id not in seen
                ),
                key=lambda item: abs(item.position - source.position),
            )
            for sibling in siblings[:2]:
                expanded.append(sibling)
                seen.add(sibling.id)
        return Result(current, expanded, departments, incomplete, regulations)
