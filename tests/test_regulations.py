import json
import os
from collections import defaultdict
from secrets import token_hex

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import make_engine
from app.embedding import E5
from app.indexing import Indexer
from app.llm import Llama
from app.main import create_app
from app.parsing import Parser
from app.retrieval import Retriever
from tests.conftest import ROOT, ask, auth, session

CORPUS = {
    "tech": ("Организация проектной деятельности Тех дирекции", "Техническая дирекция"),
    "business": ("Проектная деятельность ДБРЦТ", "ДБРЦТ"),
    "infosec_presale": ("Пресейловая деятельность Дирекции ИБ", "Дирекция ИБ"),
    "infosec_project": ("Проектная деятельность Дирекции ИБ", "Дирекция ИБ"),
}
CASES_PATH = ROOT / "tests" / "regulation_cases.json"
if not CASES_PATH.is_file():
    if os.getenv("RAG_TEST_REGULATIONS") == "1":
        raise FileNotFoundError(f"Local regulation test cases required: {CASES_PATH}")
    pytest.skip("local regulation test cases are absent", allow_module_level=True)

CASES = json.loads(CASES_PATH.read_text(encoding="utf-8"))
WITH_CITATIONS = [case for case in CASES if case["citations"]]
pytestmark = [
    pytest.mark.regulations,
    pytest.mark.skipif(os.getenv("RAG_TEST_REGULATIONS") != "1", reason="opt-in corpus check"),
]
needs_models = pytest.mark.skipif(
    os.getenv("RAG_TEST_LIVE") != "1", reason="opt-in local model check"
)


def normalized(text):
    return " ".join(text.casefold().replace("ё", "е").split())


def contains_passage(candidates, evidence):
    title = CORPUS[evidence["document"]][0]
    return any(
        candidate_title == title
        and clause == evidence["clause"]
        and all(normalized(fragment) in normalized(text) for fragment in evidence["contains"])
        for candidate_title, clause, text in candidates
    )


@pytest.fixture(scope="module")
def sources():
    result = {}
    for key, (title, _department) in CORPUS.items():
        path = ROOT / "docs" / f"{title}.docx"
        if not path.is_file():
            pytest.fail(f"Missing source for {key}: {path.name}")
        result[key] = path
    return result


@pytest.fixture(scope="module")
def parsed(sources):
    result = defaultdict(list)
    parser = Parser(Settings(_env_file=None, ocr_enabled=False))
    for key, path in sources.items():
        for block in parser.parse(path.name, path.read_bytes()):
            result[key].append((path.stem, block.clause, block.text))
    return result


@pytest.mark.parametrize("case", WITH_CITATIONS, ids=[case["id"] for case in WITH_CITATIONS])
def test_cited_passages_are_in_docx(case, parsed):
    for evidence in case["citations"]:
        assert contains_passage(parsed[evidence["document"]], evidence), (
            evidence["document"],
            evidence["clause"],
        )


def index_corpus(sources, tmp_path_factory, *, tag_departments):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path_factory.mktemp("regulations"),
        model_dir=ROOT / "models",
        ocr_enabled=False,
        smtp_host="",
        quality_email="",
        imap_host="",
    )
    engine = make_engine(settings.database)
    config = Config(str(ROOT / "alembic.ini"))
    config.attributes["engine"] = engine
    command.upgrade(config, "head")
    embedder = E5(settings)
    indexer = Indexer(engine, settings, embedder)
    for key, path in sources.items():
        title, department = CORPUS[key]
        indexer.stage(
            path.name, path.read_bytes(), title, department if tag_departments else "", "", "", None
        )
        assert indexer.run_one()
    yield settings, engine, embedder
    engine.dispose()


@pytest.fixture(scope="module")
def indexed(sources, tmp_path_factory):
    yield from index_corpus(sources, tmp_path_factory, tag_departments=True)


@needs_models
@pytest.mark.parametrize("case", WITH_CITATIONS, ids=[case["id"] for case in WITH_CITATIONS])
def test_hybrid_retrieval_finds_reference(case, indexed):
    settings, engine, embedder = indexed
    result = Retriever(engine, settings, embedder).search(
        case["question"],
        {"departments": case["departments"]},
    )
    assert result.regulations == 4 and not result.incomplete
    candidates = [
        (source.title, source.location["clause"], source.text) for source in result.sources
    ]
    for evidence in case["citations"]:
        assert contains_passage(candidates, evidence), (
            evidence["document"],
            evidence["clause"],
            [(title, clause) for title, clause, _ in candidates],
        )


def corpus_client(corpus):
    settings, engine, embedder = corpus
    llama = Llama(settings)
    token = token_hex(32)
    with TestClient(create_app(settings, engine=engine, embedder=embedder, llama=llama)) as client:
        yield client, token


@pytest.fixture(scope="module")
def employee_api(indexed):
    yield from corpus_client(indexed)


@pytest.fixture(scope="module")
def untagged_api(sources, tmp_path_factory):
    for corpus in index_corpus(sources, tmp_path_factory, tag_departments=False):
        yield from corpus_client(corpus)


@needs_models
@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_agent_behavior(case, request):
    fixture = "untagged_api" if case.get("infer_department") else "employee_api"
    client, token = request.getfixturevalue(fixture)
    thread = session(client, token)
    if case.get("clarification"):
        first = ask(client, token, thread, case["question"])
        assert first["action"] == case["first_action"]
        assert first["clarification"]["field"] == "department"
        response = ask(client, token, thread, case["clarification"], mode="clarification")
    else:
        context = {} if case.get("infer_department") else {"departments": case["departments"]}
        response = ask(client, token, thread, case["question"], **context)
    sources = response["sources"]
    observed = [
        (source["title"], source.get("clause"), source.get("text", "")) for source in sources
    ]
    assert response["action"] == case["action"], (
        response["action"],
        [(title, clause) for title, clause, _ in observed],
    )
    if case["action"] == "ESCALATE":
        assert response.get("ticket_id") and not sources
        ticket = client.get(f"/api/tickets/{response['ticket_id']}", headers=auth(token))
        assert ticket.json()["mail_status"] == "unconfigured"
        return
    assert not response.get("ticket_id")
    for evidence in case["citations"]:
        assert contains_passage(observed, evidence), (
            evidence["document"],
            evidence["clause"],
            [(title, clause) for title, clause, _ in observed],
        )
    if case["action"] == "MULTI_CONTEXT":
        assert {source["department"] for source in sources} == set(case["departments"])
    if summary := case.get("summary"):
        assert response["summarized"], [(title, clause) for title, clause, _ in observed]
        text = normalized(response["text"])
        assert all(any(normalized(term) in text for term in group) for group in summary)
        assert [source["clause"] for source in sources] == case["source_order"]
