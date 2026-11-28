from pathlib import Path
from secrets import token_hex

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import make_engine
from app.indexing import Indexer
from app.llm import Action, Decision
from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]
REGULATION = "3.2. Пломбированную копию выдаёт архивариус после регистрации заявки."
COMPLEX_A = "4.1. Пломбированную копию регистрируют в журнале лаборатории."
COMPLEX_B = "4.1. Пломбированную копию регистрируют в карточке участка."
QUESTION = "Кто выдаёт пломбированную копию?"
GAP = "Каков срок утилизации пломбированной копии после регистрации?"
FAQ_QUESTION = "Каков срок утилизации пломбированной копии?"
FAQ_ANSWER = "Пломбированную копию утилизируют спустя шесть календарных дней."


class FixtureEmbedder:
    """Synthetic ranking fixture for tests without model weights."""

    space = "test-space"

    def load(self):
        return None

    def count(self, text):
        return len(self.offsets(text))

    def offsets(self, text):
        import re

        return [match.span() for match in re.finditer(r"\S+", text)]

    def encode(self, texts, *, query=False):
        return np.stack([np.eye(1, 384, dtype="<f4")[0] for _ in texts])


class FixtureLlama:
    """Deterministic decisions that exercise Python policy and persistence."""

    def __init__(self):
        self.calls = []
        self.histories = []
        self.override = None

    async def ready(self):
        return True

    async def decide(self, question, context, sources, remaining, *, verify=False, history=None):
        self.calls.append((question, context.copy(), remaining, verify))
        self.histories.append(history or [])
        decision = Decision(
            action=Action.PARTIAL, evidence=[], field=None, material_gap=False, answer=[]
        )
        if self.override is not None:
            decision = self.override
        elif question == QUESTION:
            decision.action = Action.ANSWER
            decision.evidence = [
                i for i, source in enumerate(sources, 1) if source.text == REGULATION
            ]
        elif "Как регистрировать" in question:
            if not context.get("departments") and not context.get("department_unknown"):
                decision.action = Action.CLARIFY
                decision.field = "department"
            else:
                decision.action = Action.MULTI_CONTEXT
                decision.evidence = [
                    i
                    for i, source in enumerate(sources, 1)
                    if source.text in (COMPLEX_A, COMPLEX_B)
                ]
        elif "утилиз" in question:
            decision.evidence = [
                i
                for i, source in enumerate(sources, 1)
                if source.kind == "expert" and source.text == FAQ_ANSWER
            ]
            decision.action = Action.ANSWER if decision.evidence else Action.ESCALATE
            decision.material_gap = not decision.evidence
        elif "погода" in question:
            decision.action = Action.OUT_OF_SCOPE
        return decision, sources


@pytest.fixture
def store(tmp_path):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        model_dir=ROOT / "models",
        smtp_host="mail.example.test",
        smtp_from="agent@example.test",
        lan_employee_email="user@example.test",
        quality_email="quality@example.test",
        imap_host="mail.example.test",
        imap_user="agent@example.test",
        mail_authserv_id="edge.example.test",
        expert_addresses={"expert@example.test"},
    )
    engine = make_engine(settings.database)
    config = Config(str(ROOT / "alembic.ini"))
    config.attributes["engine"] = engine
    command.upgrade(config, "head")
    yield settings, engine
    engine.dispose()


@pytest.fixture
def stack(store):
    settings, engine = store
    embedder, llama = FixtureEmbedder(), FixtureLlama()
    indexer = Indexer(engine, settings, embedder)
    ids = [
        indexer.stage(
            "fixture.txt",
            text.encode(),
            title,
            department,
            "",
            "",
            None,
        )[0]
        for title, department, text in (
            ("Учебный порядок выдачи", "", REGULATION),
            ("Учебный порядок регистрации Лаборатории", "Лаборатория", COMPLEX_A),
            ("Учебный порядок регистрации Участка", "Участок", COMPLEX_B),
        )
    ]
    for _ in ids:
        assert indexer.run_one()
    app = create_app(settings, engine=engine, embedder=embedder, llama=llama)
    user = token_hex(32)
    outsider = token_hex(32)
    admin = token_hex(32)
    with TestClient(app) as client:
        yield client, indexer, llama, user, outsider, admin, ids


def auth(token):
    return {"X-RAG-Client": token, "X-RAG-Request": "1"}


def session(client, token):
    response = client.post("/api/chat/sessions", headers=auth(token))
    assert response.status_code == 201, response.text
    return response.json()["id"]


def ask(client, token, session_id, text, **kwargs):
    response = client.post(
        f"/api/chat/sessions/{session_id}/messages",
        headers=auth(token),
        json={"text": text, **kwargs},
    )
    assert response.status_code == 200, response.text
    return response.json()
