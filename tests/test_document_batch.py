from datetime import UTC, datetime
from io import BytesIO
from zipfile import ZipFile

from docx import Document
from sqlalchemy import update

from app.db import jobs, write
from app.parsing import Parser, detect_version
from tests.conftest import QUESTION, ask, auth, session


def package(parts: dict[str, str]) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, text in parts.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_batch_upload_indexes_valid_files_and_reports_each_rejection(stack):
    client, indexer, _, _, _, browser, _ = stack
    files = [
        ("files", ("Положение.txt", "Версия: 2.7\n1.1. Допуск обязателен.".encode())),
        ("files", ("График.csv", "Роль;Срок\nСекретарь;5 дней".encode())),
        ("files", ("Unknown.exe", b"executable")),
    ]
    payload = {"modified": ["2026-03-02", "2025-06-16", "2024-05-01"]}
    response = client.post("/api/documents/batch", headers=auth(browser), files=files, data=payload)
    assert response.status_code == 202, response.text
    received = response.json()["files"]
    assert received[2] == {"filename": "Unknown.exe", "error": "UNSUPPORTED_FILE"}
    assert (
        client.post(
            "/api/documents/batch", headers=auth(browser), files=files, data=payload
        ).json()["files"]
        == received
    )
    assert indexer.run_one() and indexer.run_one() and not indexer.run_one()

    docs = {doc["id"]: doc for doc in client.get("/api/documents", headers=auth(browser)).json()}
    assert docs[received[0]["id"]]["title"] == "Положение"
    assert docs[received[0]["id"]]["version"] == "2.7"
    assert docs[received[1]["id"]]["title"] == "График"
    assert docs[received[1]["id"]]["version"] == "2025-06-16"
    assert all(docs[item["id"]]["status"] == "indexed" for item in received[:2])


def test_batch_validates_limits_and_parallel_date_arrays(stack):
    client, _, _, _, _, browser, _ = stack
    files = [("files", (f"file-{i}.txt", b"1. Accept.")) for i in range(21)]
    response = client.post("/api/documents/batch", headers=auth(browser), files=files)
    assert response.status_code == 422 and response.json()["detail"] == "TOO_MANY_FILES"
    mismatched = client.post(
        "/api/documents/batch",
        headers=auth(browser),
        files=files[:2],
        data={"modified": "2026-03-02"},
    )
    assert mismatched.status_code == 422 and mismatched.json()["detail"] == "INVALID_FILE_DATES"


def test_deleting_document_withdraws_citations_and_cancels_indexing(stack):
    client, indexer, _, browser, _, _, ids = stack
    active_chat = session(client, browser)
    source = ask(client, browser, active_chat, QUESTION)["sources"][0]
    document = f"/api/documents/{ids[0]}"
    _, waiting = indexer.stage("pending.txt", b"Pending revision.", "Pending", "", "", "", ids[0])
    _, running = indexer.stage("running.txt", b"Running revision.", "Running", "", "", "", ids[0])
    with write(indexer.engine) as connection:
        connection.execute(
            update(jobs).where(jobs.c.id == running).values(status="running", lease_token="worker")
        )
    assert client.delete(document).status_code == 403
    assert client.delete(document, headers=auth(browser)).status_code == 204
    assert client.get(document).status_code == 404
    assert client.get(source["document_url"]).status_code == 404
    assert client.get(source["url"]).status_code == 404
    assert ids[0] not in {doc["id"] for doc in client.get("/api/documents").json()}
    for job_id in (waiting, running):
        assert client.get(f"/api/indexing/jobs/{job_id}").json()["status"] == "superseded"
    assert not indexer.run_one()
    history = client.get(f"/api/chat/sessions/{active_chat}/messages", headers=auth(browser)).json()
    assert history["messages"][1]["sources"][0]["inactive"]


def test_version_uses_embedded_creation_and_allows_manual_override(stack):
    doc = Document()
    doc.core_properties.created = datetime(2023, 7, 13, tzinfo=UTC)
    doc.add_paragraph("1. Требования к выдаче")
    buffer = BytesIO()
    doc.save(buffer)
    raw = buffer.getvalue()
    assert detect_version("rules.docx", raw, modified="2026-03-04") == "2023-07-13"
    assert (
        detect_version("report.pdf", b"%PDF-1.7 /CreationDate (D:20200105143300)") == "2020-01-05"
    )
    assert detect_version("notes.txt", b"Procedure", modified="2026-02-31") == ""
    assert (
        detect_version("rules.docx", raw, created="2023-08-20", modified="2026-03-04")
        == "2023-08-20"
    )
    client, indexer, _, _, _, browser, _ = stack
    response = client.post(
        "/api/documents/upload",
        headers=auth(browser),
        files={"file": ("rules.docx", raw)},
        data={"title": "Выдача", "version": "3.17", "modified": "2026-03-04"},
    )
    assert response.status_code == 202
    assert indexer.run_one()
    doc_id = response.json()["id"]
    details = client.get(f"/api/documents/{doc_id}/versions", headers=auth(browser)).json()
    assert details[0]["label"] == "3.17"


def test_uses_office_text_and_never_evaluates_a_formula(store):
    settings, _ = store
    parser = Parser(settings)
    xlsx = package(
        {
            "xl/workbook.xml": '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Сроки" r:id="rId1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="/xl/worksheets/sheet1.xml"/></Relationships>',
            "xl/worksheets/sheet1.xml": '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row><c r="A1" t="inlineStr"><is><t>Срок</t></is></c></row><row><c r="A2"><v>10</v></c><c r="B2"><f>UNTRUSTED()</f></c></row></sheetData></worksheet>',
        }
    )
    pptx = package(
        {
            "ppt/presentation.xml": '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:sldIdLst><p:sldId r:id="rId1"/></p:sldIdLst></p:presentation>',
            "ppt/_rels/presentation.xml.rels": '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="slides/slide2.xml"/></Relationships>',
            "ppt/slides/slide2.xml": '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>Фиктивное правило</a:t></a:r></a:p></p:sld>',
        }
    )
    odt = package(
        {
            "mimetype": "application/vnd.oasis.opendocument.text",
            "content.xml": '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><text:p>2.3. Применять по договору.</text:p></office:body></office:document-content>',
        }
    )
    cells = parser.parse("numbers.xlsx", xlsx)
    assert [(cell.section, cell.text) for cell in cells] == [
        ("Сроки", "Срок"),
        ("Сроки", "Срок: 10"),
    ]
    pages = parser.parse("slides.pptx", pptx)
    assert [(page.page, page.text) for page in pages] == [(1, "Фиктивное правило")]
    assert parser.parse("policy.odt", odt)[0].clause == "2.3"
