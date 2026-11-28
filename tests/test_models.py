import os
import smtplib
import ssl
from email.message import EmailMessage
from io import BytesIO
from pathlib import Path
from secrets import token_hex

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app.embedding import E5
from app.expert import MailWorker
from app.indexing import Indexer
from app.llm import Llama
from app.main import create_app
from app.parsing import Parser
from app.retrieval import Retriever
from tests.conftest import (
    COMPLEX_A,
    COMPLEX_B,
    FAQ_ANSWER,
    FAQ_QUESTION,
    GAP,
    QUESTION,
    REGULATION,
    FixtureLlama,
    ask,
    auth,
    session,
)
from tests.mail_fixture import loopback_gateway

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("RAG_TEST_LIVE") != "1", reason="explicit live model check"),
]


def test_real_onnx_and_bilingual_search(store):
    settings, engine = store
    e5 = E5(settings)
    indexer = Indexer(engine, settings, e5)
    data = [
        ("Калибровка", "Калибровка спектрометра выполняется с помощью эталонных образцов."),
        ("Storage", "Encrypted backups are kept in the secure offsite vault."),
        ("Kitchen", "Fresh oranges and pears are offered for lunch each Friday."),
        ("Учебный отпуск", "Учебный отпуск оформляют по справке-вызову из университета."),
    ]
    for title, body in data:
        indexer.stage("fixture.txt", body.encode(), title, "", "", "", None)
        assert indexer.run_one()
    vectors = e5.encode([question for question, _body in data], query=True)
    assert vectors.shape == (4, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    retriever = Retriever(engine, settings, e5)
    for question, expected in [
        ("Как выполняется калибровка спектрометра?", "Калибровка"),
        ("How should we calibrate the spectrometer?", "Калибровка"),
        ("Где хранятся зашифрованные резервные копии?", "Storage"),
        ("Where are encrypted backups stored?", "Storage"),
    ]:
        assert retriever.search(question, {}).sources[0].title == expected, question


def test_real_qwen_s1_and_s2(store):
    settings, engine = store
    e5, llama = E5(settings), Llama(settings)
    indexer = Indexer(engine, settings, e5)
    for title, department, body in [
        ("Учебный порядок выдачи", "", REGULATION),
        ("Учебный порядок регистрации Лаборатории", "Лаборатория", COMPLEX_A),
        ("Учебный порядок регистрации Участка", "Участок", COMPLEX_B),
    ]:
        indexer.stage("fixture.txt", body.encode(), title, department, "", "", None)
        assert indexer.run_one()
    employee = token_hex(32)
    with TestClient(create_app(settings, engine=engine, embedder=e5, llama=llama)) as client:
        thread = session(client, employee)
        answer = ask(client, employee, thread, QUESTION)
        assert answer["action"] == "ANSWER", answer
        assert REGULATION in [source["text"] for source in answer["sources"]]
        clarify = ask(client, employee, thread, "Как регистрировать пломбированную копию?")
        assert clarify["action"] == "CLARIFY", clarify
        assert clarify["clarification"]["field"] == "department", clarify
        complex_answer = ask(client, employee, thread, "Лаборатория, Участок", mode="clarification")
        assert complex_answer["action"] == "MULTI_CONTEXT", complex_answer
        assert {source["department"] for source in complex_answer["sources"]} == {
            "Лаборатория",
            "Участок",
        }


@pytest.mark.parametrize("real_llama", [False, True], ids=["wire", "qwen_and_wire"])
def test_loopback_tls_s3(store, tmp_path, monkeypatch, real_llama):
    initial_settings, engine = store
    with loopback_gateway(tmp_path, monkeypatch) as (smtp_port, imap_port, delivered):
        settings = initial_settings.model_copy(
            update={
                "smtp_host": "127.0.0.1",
                "smtp_port": smtp_port,
                "lan_employee_email": "employee@example.test",
                "imap_host": "127.0.0.1",
                "imap_port": imap_port,
            }
        )
        e5 = E5(settings)
        llama = Llama(settings) if real_llama else FixtureLlama()
        indexer, mail = Indexer(engine, settings, e5), MailWorker(engine, settings)
        regulation = REGULATION + "\n5.1. Утилизацию пломбированной копии оформляют актом."
        indexer.stage(
            "fixture.txt",
            regulation.encode(),
            "Учебный регламент выдачи и утилизации копий",
            "",
            "",
            "",
            None,
        )
        assert indexer.run_one()
        employee = token_hex(32)
        with TestClient(create_app(settings, engine=engine, embedder=e5, llama=llama)) as client:
            response = ask(client, employee, session(client, employee), GAP)
            assert response["action"] == "ESCALATE", response
            ticket = "/api/tickets/" + response["ticket_id"]
            assert mail.send_one()
            sent, envelope = delivered[0]
            assert set(envelope) == {"employee@example.test", "quality@example.test"}
            assert client.get(ticket, headers=auth(employee)).json()["mail_status"] == "accepted"

            reply = EmailMessage()
            reply["From"] = "expert@example.test"
            reply["To"] = "agent@example.test"
            reply["Subject"] = "Re: " + str(sent["Subject"])
            reply["Message-ID"] = "<fixture-final@example.test>"
            reply["In-Reply-To"] = str(sent["Message-ID"])
            reply.set_content(f"{settings.final_marker}\nВопрос FAQ: {FAQ_QUESTION}\n{FAQ_ANSWER}")
            with smtplib.SMTP_SSL(
                "127.0.0.1", smtp_port, context=ssl.create_default_context()
            ) as smtp:
                smtp.login("expert@example.test", "test")
                assert smtp.send_message(reply) == {}
            assert mail.poll() == 1
            assert mail.poll() == 0
            assert indexer.run_one()
            assert client.get(ticket, headers=auth(employee)).json()["status"] == "resolved"
            reused = ask(
                client,
                employee,
                session(client, employee),
                "Через сколько дней утилизируют пломбированную копию?",
            )
            assert "ticket_id" not in reused and reused["action"] == "ANSWER", reused
            assert any(
                source["kind"] == "expert" and source["text"] == FAQ_ANSWER
                for source in reused["sources"]
            )


def native_pdf(text: str) -> bytes:
    content = f"BT /F1 14 Tf 60 700 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
    ]
    result = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, 1):
        offsets.append(len(result))
        result.extend(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = len(result)
    result.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets[1:]:
        result.extend(f"{offset:010d} 00000 n \n".encode())
    result.extend(f"trailer\n<< /Root 1 0 R /Size 6 >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return bytes(result)


def test_real_liteparse_ocr_preserves_ru_en_numbers_and_negations(store):
    settings, _engine = store
    parser = Parser(settings.model_copy(update={"ocr_enabled": True}))
    native = "Do not start inspection before approval. The review period is 14 calendar days."
    text = Parser(settings).parse("native.pdf", native_pdf(native))
    assert any(native in item.text and item.method == "native" and item.page == 1 for item in text)

    font_candidates = [
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    font_path = next((path for path in font_candidates if path.is_file()), None)
    if font_path is None:
        pytest.skip("A local font with Latin and Cyrillic glyphs is required")
    font = ImageFont.truetype(str(font_path), 39)
    with Image.new("RGB", (1500, 410), "white") as fixture:
        draw = ImageDraw.Draw(fixture)
        draw.text(
            (40, 70), "Не начинать работы до согласования. Срок 14 дней.", font=font, fill="black"
        )
        draw.text(
            (40, 170), "Do not start work before approval. Wait 14 days.", font=font, fill="black"
        )
        png = BytesIO()
        scan = BytesIO()
        fixture.save(png, "PNG")
        fixture.save(scan, "PDF", resolution=150)
    for filename, data in (("scan.png", png.getvalue()), ("scan.pdf", scan.getvalue())):
        blocks = parser.parse(filename, data)
        text = " ".join(" ".join(block.text.split()) for block in blocks)
        assert "Не начинать" in text, text
        assert "Do not start" in text, text
        assert text.count("14") >= 2, text
        assert all(block.method == "ocr" for block in blocks)
