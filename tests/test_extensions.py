import sqlite3
from argparse import Namespace
from contextlib import closing
from secrets import token_hex

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import make_engine
from app.indexing import Indexer
from app.launcher import compose, windows
from app.main import create_app
from tests.conftest import ROOT, FixtureEmbedder, FixtureLlama, auth

ARCHIVE = "/api/corpus/archive"


def standalone(settings):
    engine = make_engine(settings.database)
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.attributes["engine"] = engine
    command.upgrade(cfg, "head")
    embedding = FixtureEmbedder()
    indexer = Indexer(engine, settings, embedding)
    app = create_app(settings, engine=engine, embedder=embedding, llama=FixtureLlama())
    return engine, indexer, app


def test_archive_round_trip_permissions_duplicates_and_corruption(stack, tmp_path):
    client, _, _, employee, _, administrator, _ = stack
    assert client.get(ARCHIVE).status_code == 200
    export = client.get(ARCHIVE, headers=auth(administrator))
    assert export.status_code == 200
    archive = tmp_path / "saved.sqlite3"
    archive.write_bytes(export.content)
    with closing(sqlite3.connect(archive)) as source:
        assert source.execute("SELECT name FROM sqlite_schema WHERE type='table'").fetchall() == [
            ("regulations",)
        ]
        assert source.execute("SELECT count(*) FROM regulations").fetchone() == (3,)

    settings = Settings(_env_file=None, data_dir=tmp_path / "new")
    engine, indexer, app = standalone(settings)
    token = token_hex(32)

    def upload(destination, data):
        return destination.post(
            ARCHIVE, headers=auth(token), files={"file": ("saved.sqlite3", data)}
        )

    with TestClient(app) as target:
        assert upload(target, b"not SQLite").status_code == 422
        with closing(sqlite3.connect(archive)) as source:
            source.execute("UPDATE regulations SET original = ? WHERE rowid = 3", (b"altered",))
            source.commit()
        assert upload(target, archive.read_bytes()).status_code == 422
        assert target.get("/api/indexing/jobs", headers=auth(token)).json() == []
        assert not (settings.data_dir / "originals").exists()
        assert upload(target, export.content).json() == {"queued": 3, "skipped": 0, "conflicts": 0}
        assert upload(target, export.content).json() == {"queued": 0, "skipped": 3, "conflicts": 0}
        for _ in range(3):
            assert indexer.run_one()
        docs = target.get("/api/documents", headers=auth(token)).json()
        assert len(docs) == 3
        assert all(doc["status"] == "indexed" for doc in docs)
        indexer.stage(
            "new.txt",
            b"new revision",
            docs[0]["title"],
            docs[0]["department"],
            "2",
            "",
            docs[0]["id"],
        )
        assert indexer.run_one()
        assert upload(target, export.content).json() == {"queued": 0, "skipped": 2, "conflicts": 1}


def test_widget_origins_are_explicit_and_frontend_is_protected(tmp_path):
    with pytest.raises(ValueError):
        Settings(_env_file=None, widget_origins=["https://portal.example; default-src *"])
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        widget_origins=["https://portal.example", "http://localhost:4000"],
    )
    _, _, app = standalone(settings)
    with TestClient(app) as client:
        csp = client.get("/widget").headers["Content-Security-Policy"]
        assert "frame-ancestors https://portal.example http://localhost:4000" in csp
        assert client.get("/").headers["Content-Security-Policy"] == "frame-ancestors 'none'"
        assert client.get("/api/auth/me").status_code == 404


@pytest.mark.parametrize(
    ("visible_gpu", "mtp", "expected"),
    [
        (True, True, [(True, True), (True, False), (False, False)]),
        (True, False, [(True, False), (False, False)]),
        (False, False, [(False, False)]),
    ],
)
def test_windows_launcher_falls_back_to_cpu(tmp_path, monkeypatch, visible_gpu, mtp, expected):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "runtime",
        model_dir=tmp_path / "models",
        llm_mtp=mtp,
    )
    attempted = []
    monkeypatch.setattr("app.launcher.get_settings", lambda: settings)
    monkeypatch.setattr("app.launcher.prepare", lambda _models: None)
    monkeypatch.setattr("app.launcher.has_nvidia", lambda: visible_gpu)
    monkeypatch.setattr("app.launcher.cuda_device", lambda _binary: True)

    def closed_port(*_args, **_kwargs):
        raise OSError

    monkeypatch.setattr("app.launcher.socket.create_connection", closed_port)
    engine = make_engine(settings.database)
    config = Config(str(ROOT / "alembic.ini"))
    config.attributes["engine"] = engine
    command.upgrade(config, "head")
    engine.dispose()
    monkeypatch.setattr("app.launcher.command.upgrade", lambda *_args: None)
    monkeypatch.setattr(
        "app.launcher.prepare_windows_runtime",
        lambda path, cuda: path / ("cuda.exe" if cuda else "cpu.exe"),
    )

    def run(_settings, binary, cuda, *, open_browser, mtp=False):
        assert binary.stem == ("cuda" if cuda else "cpu")
        assert not open_browser
        attempted.append((cuda, mtp))
        return not cuda

    monkeypatch.setattr("app.launcher.run_local", run)
    windows(Namespace(cpu=False, no_browser=True, prepare_only=False))
    assert attempted == expected


def test_windows_api_mode_prepares_no_local_llm(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        llm_provider="api",
        llm_url="https://provider.example/v1",
        llm_api_key="test-key",
        ocr_enabled=False,
    )
    prepared = []
    monkeypatch.setattr("app.launcher.get_settings", lambda: settings)
    monkeypatch.setattr("app.launcher.prepare", prepared.extend)
    windows(Namespace(cpu=False, no_browser=True, prepare_only=True))
    assert prepared == ["e5"]


def test_compose_retries_ready_cuda_image_without_mtp(monkeypatch):
    settings = Settings(_env_file=None, llm_provider="local", llm_mtp=True)
    calls = []

    def unexpected_host_download(_models):
        pytest.fail("Compose must prepare models inside Docker")

    monkeypatch.setattr("app.launcher.get_settings", lambda: settings)
    monkeypatch.setattr("app.launcher.prepare", unexpected_host_download)
    monkeypatch.setattr("app.launcher.has_nvidia", lambda: True)

    def run(args, *, check, env):
        action = "up" if "up" in args else "probe"
        mtp = env["RAG_LLM_MTP"]
        assert "compose.cuda.yaml" in args
        calls.append((action, mtp))
        return Namespace(returncode=int(mtp == "true"))

    monkeypatch.setattr("app.launcher.subprocess.run", run)
    compose(Namespace(cpu=False))
    assert calls == [("up", "true"), ("up", "false"), ("probe", "false")]
