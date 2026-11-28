import imaplib
import re
import smtplib
import ssl
from collections.abc import Sequence
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import formatdate, getaddresses
from hashlib import sha256
from time import time
from typing import TYPE_CHECKING

from sqlalchemy import Connection, Engine, select

from app.config import Settings
from app.db import (
    documents,
    faq,
    faq_versions,
    incoming,
    jobs,
    outbox,
    tickets,
    uid,
    versions,
    write,
)

if TYPE_CHECKING:
    from app.retrieval import Result

EMAIL = re.compile(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?")
MESSAGE_ID = re.compile(r"<[^<>\s]{1,250}>")
TICKET_ID = re.compile(r"\[RAG-([0-9a-f]{32})\]", re.I)
QUOTE = re.compile(
    r"^(?:\s*>|\s*On .+ wrote:\s*$|\s*.+писал[аи]?:\s*$|--\s*$|"
    r"\s*[- ]*(?:Original Message|Исходное сообщение)\b)",
    re.I,
)
PUBLIC_QUESTION = re.compile(r"^(?:Вопрос FAQ|FAQ question):\s*(.+)$", re.I)
PHONE = re.compile(r"(?<!\w)(?:\+\d[ .()-]*)?(?:\d[ .()-]*){10,}(?!\w)")
KNOWN_SENT_STATES = {"accepted", "accepted_partial", "uncertain", "sending"}


def active_regulations(connection: Connection) -> list[str]:
    return sorted(
        connection.execute(
            select(documents.c.active_version_id).where(
                ~documents.c.deleted,
                documents.c.kind == "regulation",
                documents.c.active_version_id.is_not(None),
            )
        ).scalars()
    )


def enqueue(
    connection: Connection,
    settings: Settings,
    session_id: str,
    user: dict,
    situation_id: str,
    question: str,
    context: dict,
    result: "Result",
) -> str:
    existing = connection.execute(
        select(tickets.c.id).where(
            tickets.c.session_id == session_id,
            tickets.c.situation_id == situation_id,
        )
    ).scalar_one_or_none()
    if existing:
        return existing
    comparable = connection.execute(
        select(
            tickets.c.id,
            tickets.c.question,
            tickets.c.context,
        ).where(
            tickets.c.session_id == session_id,
            tickets.c.user_id == user["id"],
            tickets.c.status.in_(["queued", "indexing", "review_required"]),
        )
    ).all()
    normalized = " ".join(question.casefold().split())
    for candidate in comparable:
        if (
            candidate.context == context
            and " ".join(candidate.question.casefold().split()) == normalized
        ):
            return candidate.id
    ticket_id = uid()
    connection.execute(
        tickets.insert().values(
            id=ticket_id,
            session_id=session_id,
            user_id=user["id"],
            situation_id=situation_id,
            question=question,
            context=context,
            source_versions=active_regulations(connection),
            index_revision=result.revision,
        )
    )
    domain = settings.smtp_from.partition("@")[2] or "rag.local"
    connection.execute(
        outbox.insert().values(
            ticket_id=ticket_id,
            message_id=f"<rag-{ticket_id}@{domain}>",
            sender=settings.smtp_from,
            recipient=settings.quality_email,
            cc=user["email"],
        )
    )
    return ticket_id


def addresses(values: Sequence[str]) -> list[str]:
    return [address.casefold() for _, address in getaddresses(values) if EMAIL.fullmatch(address)]


def authenticated_expert(message: EmailMessage, settings: Settings) -> str | None:
    received = addresses(message.get_all("From", []))
    if len(received) != 1 or received[0] not in {
        address.casefold() for address in settings.expert_addresses
    }:
        return None
    headers = []
    for value in message.get_all("Authentication-Results", []):
        name, _, methods = str(value).partition(";")
        if name.strip().casefold() == settings.mail_authserv_id.casefold():
            headers.append(methods)
    # The dedicated ingress strips untrusted instances of its authserv-id.
    if len(headers) != 1:
        return None
    if not re.match(
        rf'\s*auth\s*=\s*pass\s+smtp\.auth\s*=\s*"?{re.escape(received[0])}"?\s*(?:;|$)',
        headers[0],
        re.I,
    ):
        return None
    return received[0]


def public_reply(message: EmailMessage, marker: str) -> tuple[str, str] | None:
    if (
        str(message.get("Auto-Submitted", "no")).casefold() != "no"
        or str(message.get("Precedence", "")).casefold() in {"bulk", "list", "junk"}
        or message.get("List-Id")
        or message.get("X-Autoreply")
        or message.get_content_type() == "multipart/report"
    ):
        return None
    part = message.get_body(preferencelist=("plain",))
    if part is None:
        return None
    new_lines = []
    for line in part.get_content().splitlines():
        if QUOTE.match(line):
            break
        new_lines.append(line.strip())
    new_text = "\n".join(new_lines).strip()
    if not new_text.casefold().startswith(marker.casefold()):
        return None
    payload = new_text[len(marker) :].strip()
    public_question, _, answer = payload.partition("\n")
    match = PUBLIC_QUESTION.fullmatch(public_question)
    answer = answer.strip()
    if not match or not answer or len(answer) > 6000 or len(match[1]) > 500:
        return None
    if EMAIL.search(payload) or PHONE.search(payload):
        return None
    return match[1].strip(), answer


def receive(engine: Engine, settings: Settings, raw: bytes) -> bool:
    if not settings.imap_ready or len(raw) > settings.mail_max_bytes:
        return False
    message = BytesParser(policy=policy.default).parsebytes(raw)
    if message.defects or len(message.get_all("From", [])) != 1:
        return False
    sender = authenticated_expert(message, settings)
    reply_public = public_reply(message, settings.final_marker) if sender else None
    message_ids = message.get_all("Message-ID", [])
    if not reply_public or len(message_ids) != 1 or not MESSAGE_ID.fullmatch(str(message_ids[0])):
        return False
    message_id = str(message_ids[0])
    references = set(
        MESSAGE_ID.findall(
            " ".join(str(message.get(header, "")) for header in ("In-Reply-To", "References"))
        )
    )
    if not references or len(references) > 50:
        return False
    subject_tickets = set(TICKET_ID.findall(str(message.get("Subject", ""))))
    with write(engine) as connection:
        matched = (
            connection.execute(
                select(tickets, outbox.c.status.label("mail_status"))
                .join(outbox, outbox.c.ticket_id == tickets.c.id)
                .where(outbox.c.message_id.in_(references))
            )
            .mappings()
            .all()
        )
        if len(matched) != 1:
            return False
        ticket = matched[0]
        if (
            ticket.mail_status not in KNOWN_SENT_STATES
            or (subject_tickets and subject_tickets != {ticket.id})
            or connection.execute(
                select(incoming.c.id).where(
                    incoming.c.message_id == message_id,
                )
            ).scalar()
            or connection.execute(select(faq.c.id).where(faq.c.ticket_id == ticket.id)).scalar()
        ):
            return False
        public_question, answer = reply_public
        review = active_regulations(connection) != ticket.source_versions or ticket.context.get(
            "department_unknown", False
        )
        audit_id, doc_id, version_id, faq_id = uid(), uid(), uid(), uid()
        title = f"FAQ · {public_question}"
        depts = ticket.context.get("departments", [])
        department = depts[0] if len(depts) == 1 else ""
        connection.execute(
            incoming.insert().values(
                id=audit_id,
                ticket_id=ticket.id,
                sender=sender,
                message_id=message_id,
                raw=raw,
            )
        )
        connection.execute(
            documents.insert().values(
                id=doc_id,
                title=title,
                department=department,
                kind="expert",
            )
        )
        connection.execute(
            versions.insert().values(
                id=version_id,
                document_id=doc_id,
                filename="",
                blob="",
                checksum=sha256(answer.encode()).hexdigest(),
                title=title,
                department=department,
            )
        )
        connection.execute(
            faq.insert().values(
                id=faq_id,
                ticket_id=ticket.id,
                message_id=audit_id,
                document_id=doc_id,
                question=public_question,
                answer=answer,
                context=ticket.context,
                review_required=review,
            )
        )
        if ticket.source_versions:
            connection.execute(
                faq_versions.insert(),
                [
                    {"faq_id": faq_id, "version_id": source_id}
                    for source_id in ticket.source_versions
                ],
            )
        if not review:
            connection.execute(jobs.insert().values(version_id=version_id))
        connection.execute(
            tickets.update()
            .where(tickets.c.id == ticket.id)
            .values(
                status="review_required" if review else "indexing",
            )
        )
    return True


def message_for(row: dict, settings: Settings) -> EmailMessage:
    message = EmailMessage()
    message["From"] = row["sender"]
    message["To"] = row["recipient"]
    message["Cc"] = row["cc"]
    message["Reply-To"] = (
        settings.imap_user if EMAIL.fullmatch(settings.imap_user) else row["sender"]
    )
    message["Date"] = formatdate(localtime=False)
    message["Subject"] = f"[RAG-{row['ticket_id']}] Запрос разъяснения"
    message["Message-ID"] = row["message_id"]
    message.set_content(
        f"Вопрос сотрудника\n{row['question']}\n\n"
        f"Подтверждённый контекст\n{row['context']}\n\n"
        "Для публикации разъяснения ответьте на это письмо. Начните сообщение так:\n"
        f"{settings.final_marker}\nВопрос FAQ: <обобщённая формулировка>\n"
        "<публичное разъяснение с условиями применимости>\n\n"
        "Уберите из публичных полей персональные сведения и идентификаторы отдельных проектов."
    )
    return message


class MailWorker:
    def __init__(self, engine: Engine, settings: Settings):
        self.engine, self.settings = engine, settings
        self.uid_validity: bytes | None = None
        self.last_uid = 0

    def send_one(self) -> bool:
        if not self.settings.smtp_ready:
            return False
        now = time()
        with write(self.engine) as connection:
            connection.execute(
                outbox.update()
                .where(
                    outbox.c.status == "sending",
                    outbox.c.next_at < now,
                )
                .values(status="uncertain", error="SMTP_INTERRUPTED")
            )
            row = (
                connection.execute(
                    select(outbox, tickets.c.question, tickets.c.context)
                    .join(tickets, tickets.c.id == outbox.c.ticket_id)
                    .where(outbox.c.status.in_(["queued", "retry"]), outbox.c.next_at <= now)
                    .order_by(outbox.c.next_at)
                    .limit(1)
                )
                .mappings()
                .one_or_none()
            )
            if not row:
                return False
            row = dict(row)
            row["sender"] = row["sender"] or self.settings.smtp_from
            row["recipient"] = row["recipient"] or self.settings.quality_email
            row["cc"] = row["cc"] or self.settings.lan_employee_email
            attempts = row["attempts"] + 1
            connection.execute(
                outbox.update()
                .where(outbox.c.id == row["id"])
                .values(
                    status="sending",
                    next_at=now + 300,
                    attempts=attempts,
                    sender=row["sender"],
                    recipient=row["recipient"],
                    cc=row["cc"],
                )
            )
        status, error = self._send(row, attempts)
        with write(self.engine) as connection:
            connection.execute(
                outbox.update()
                .where(
                    outbox.c.id == row["id"],
                    outbox.c.status == "sending",
                    outbox.c.attempts == attempts,
                )
                .values(status=status, error=error, next_at=time() + min(1800, 15 * 2**attempts))
            )
        return True

    def _send(self, row: dict, attempts: int) -> tuple[str, str | None]:
        settings = self.settings
        server = None
        submitting = False
        try:
            message = message_for(row, settings)
            if not all(EMAIL.fullmatch(row[key]) for key in ("sender", "recipient", "cc")):
                return "failed", "INVALID_MAIL_ADDRESS"
            context = ssl.create_default_context()
            if settings.smtp_starttls:
                server = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=20)
                server.starttls(context=context)
            else:
                server = smtplib.SMTP_SSL(
                    settings.smtp_host,
                    settings.smtp_port,
                    timeout=20,
                    context=context,
                )
            if settings.smtp_user:
                server.login(settings.smtp_user, settings.smtp_password.get_secret_value())
            submitting = True
            rejected = server.send_message(
                message,
                from_addr=row["sender"],
                to_addrs=list({row["recipient"], row["cc"]}),
            )
            return (
                ("accepted_partial", "SMTP_RECIPIENT_REJECTED") if rejected else ("accepted", None)
            )
        except smtplib.SMTPRecipientsRefused as failure:
            transient = any(400 <= details[0] < 500 for details in failure.recipients.values())
            return ("retry" if transient and attempts < 6 else "failed"), type(failure).__name__
        except smtplib.SMTPResponseException as failure:
            transient = 400 <= failure.smtp_code < 500
            return ("retry" if transient and attempts < 6 else "failed"), type(failure).__name__
        except (OSError, smtplib.SMTPException) as failure:
            if submitting:
                return "uncertain", type(failure).__name__
            return ("retry" if attempts < 6 else "failed"), type(failure).__name__
        except ValueError:
            return "failed", "INVALID_MAIL_MESSAGE"
        finally:
            if server is not None:
                server.close()

    def poll(self) -> int:
        settings = self.settings
        if not settings.imap_ready:
            return 0
        processed = 0
        with imaplib.IMAP4_SSL(
            settings.imap_host,
            settings.imap_port,
            ssl_context=ssl.create_default_context(),
            timeout=20,
        ) as mailbox:
            mailbox.login(settings.imap_user, settings.imap_password.get_secret_value())
            status, _ = mailbox.select(settings.imap_folder, readonly=True)
            if status != "OK":
                raise imaplib.IMAP4.error("IMAP_SELECT_FAILED")
            _, validity = mailbox.response("UIDVALIDITY")
            if validity and validity[0] != self.uid_validity:
                self.uid_validity, self.last_uid = validity[0], 0
            status, rows = mailbox.uid("search", None, f"UID {self.last_uid + 1}:*")
            if status != "OK":
                raise imaplib.IMAP4.error("IMAP_SEARCH_FAILED")
            found = sorted(int(item) for item in (rows[0] or b"").split())
            for uid_number in [item for item in found if item > self.last_uid][:40]:
                status, metadata = mailbox.uid("fetch", str(uid_number), "(RFC822.SIZE)")
                line = next((item for item in metadata if isinstance(item, bytes)), b"")
                size = re.search(rb"RFC822.SIZE (\d+)", line)
                if status != "OK":
                    raise imaplib.IMAP4.error("IMAP_SIZE_FAILED")
                if size and int(size[1]) <= settings.mail_max_bytes:
                    status, fetched = mailbox.uid("fetch", str(uid_number), "(BODY.PEEK[])")
                    if status != "OK":
                        raise imaplib.IMAP4.error("IMAP_FETCH_FAILED")
                    body = next((item[1] for item in fetched if isinstance(item, tuple)), b"")
                    try:
                        processed += receive(self.engine, settings, body)
                    except (ValueError, LookupError):
                        # Malformed MIME is skipped; database failures abort and retry the poll.
                        pass
                self.last_uid = uid_number
        return processed
